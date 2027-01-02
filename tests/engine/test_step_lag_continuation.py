"""Solver-free unit tests for the two step-lag producers (design
``specs/step05_continuation_fanout_design.md`` §5.5).

``make_step_jump`` (``_timeline.py``) and ``dtttdt_with_jump_from_source``
(``_derived/_dtttdt.py``) must share the same cross-period wrap
semantics.  Byte-parity for pre-existing shapes is enforced with
hard-coded literals CAPTURED FROM PRE-CHANGE HEAD (main 643a8fb8):
the deterministic 2-period and single-period stochastic rows below are
verbatim pre-fix output, so any drift on those shapes fails loudly.
The multi-period stochastic rows are the §4 hand-derived expectations
(DEFECT PIN — pre-fix, branch periods self-cycled and realized
continuation periods took the positional previous, i.e. the last fan
member of the previous period).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from polar_high import Param

from flextool.engine.preprocess.params._derived import dtttdt_with_jump_from_source
from flextool.engine.input._solve_state import ActiveTimeEntry
from flextool.engine.input._timeline import make_step_jump


def _ats(names_and_indices):
    return [ActiveTimeEntry(timestep=t, index=i, duration=1.0)
            for t, i in names_and_indices]


P1 = _ats([("t0001", 0), ("t0002", 1), ("t0003", 2)])
P2 = _ats([("t0004", 3), ("t0005", 4), ("t0006", 5)])

# ---------------------------------------------------------------------------
# Shared shapes
# ---------------------------------------------------------------------------

DET_ATL = {"p2035": P1, "p2040": P2}
DET_PB = [("p2035", "p2035"), ("p2040", "p2040")]
DET_SBTB: list[tuple[str, str]] = []

# Single-period stochastic: the 2day fan shape (base period + realized
# metadata row + three active branches), reduced to 3 steps.
SP_ATL = {
    "period1": P1,
    "period1_upper": P1[0:],
    "period1_lower": P1[0:],
    "period1_mid": P1[0:],
}
SP_PB = [
    ("period1", "period1"),
    ("period1", "period1_realized"),
    ("period1", "period1_upper"),
    ("period1", "period1_lower"),
    ("period1", "period1_mid"),
]
SP_SBTB = [
    ("period1_upper", "upper"),
    ("period1_lower", "lower"),
    ("period1_mid", "mid"),
    ("period1", "realized"),
]

# Multi-period stochastic (§4 shape).
MP_ATL = {"p2035": P1, "p2035_low": P1[0:],
          "p2040": P2, "p2040_low": P2[0:]}
MP_PB = [
    ("p2035", "p2035"), ("p2035", "p2035_rlz"), ("p2035", "p2035_low"),
    ("p2040", "p2040"), ("p2040", "p2040_rlz"), ("p2040", "p2040_low"),
]
MP_SBTB = [
    ("p2035_low", "low"), ("p2040_low", "low"),
    ("p2035", "rlz"), ("p2040", "rlz"),
]


# ---------------------------------------------------------------------------
# make_step_jump
# ---------------------------------------------------------------------------


def test_make_step_jump_deterministic_two_period_byte_parity() -> None:
    """Captured from PRE-change HEAD — must stay byte-identical."""
    assert make_step_jump(DET_ATL, DET_PB, DET_SBTB) == [
        ("p2035", "t0001", "t0003", "t0003", "p2040", "t0006", -5),
        ("p2035", "t0002", "t0001", "t0001", "p2035", "t0001", 1),
        ("p2035", "t0003", "t0002", "t0002", "p2035", "t0002", 1),
        ("p2040", "t0004", "t0006", "t0006", "p2035", "t0003", 1),
        ("p2040", "t0005", "t0004", "t0004", "p2040", "t0004", 1),
        ("p2040", "t0006", "t0005", "t0005", "p2040", "t0005", 1),
    ]


def test_make_step_jump_single_period_stochastic_byte_parity() -> None:
    """Captured from PRE-change HEAD (2day fan shape) — branch periods
    self-cycle, the base period wraps to the last dict key (retained
    quirk).  Must stay byte-identical."""
    assert make_step_jump(SP_ATL, SP_PB, SP_SBTB) == [
        ("period1", "t0001", "t0003", "t0003", "period1_mid", "t0003", -2),
        ("period1", "t0002", "t0001", "t0001", "period1", "t0001", 1),
        ("period1", "t0003", "t0002", "t0002", "period1", "t0002", 1),
        ("period1_upper", "t0001", "t0003", "t0003",
         "period1_upper", "t0003", -2),
        ("period1_upper", "t0002", "t0001", "t0001",
         "period1_upper", "t0001", 1),
        ("period1_upper", "t0003", "t0002", "t0002",
         "period1_upper", "t0002", 1),
        ("period1_lower", "t0001", "t0003", "t0003",
         "period1_lower", "t0003", -2),
        ("period1_lower", "t0002", "t0001", "t0001",
         "period1_lower", "t0001", 1),
        ("period1_lower", "t0003", "t0002", "t0002",
         "period1_lower", "t0002", 1),
        ("period1_mid", "t0001", "t0003", "t0003",
         "period1_mid", "t0003", -2),
        ("period1_mid", "t0002", "t0001", "t0001",
         "period1_mid", "t0001", 1),
        ("period1_mid", "t0003", "t0002", "t0002",
         "period1_mid", "t0002", 1),
    ]


def test_make_step_jump_multi_period_stochastic_continuation() -> None:
    """§4 hand-derived (DEFECT PIN): p2040 ← p2035 and p2040_low ←
    p2035_low; p2035_low self-cycles (branching-period fan); p2035
    keeps the first-period wrap quirk (last dict key = p2040_low)."""
    assert make_step_jump(MP_ATL, MP_PB, MP_SBTB) == [
        ("p2035", "t0001", "t0003", "t0003", "p2040_low", "t0006", -5),
        ("p2035", "t0002", "t0001", "t0001", "p2035", "t0001", 1),
        ("p2035", "t0003", "t0002", "t0002", "p2035", "t0002", 1),
        ("p2035_low", "t0001", "t0003", "t0003", "p2035_low", "t0003", -2),
        ("p2035_low", "t0002", "t0001", "t0001", "p2035_low", "t0001", 1),
        ("p2035_low", "t0003", "t0002", "t0002", "p2035_low", "t0002", 1),
        ("p2040", "t0004", "t0006", "t0006", "p2035", "t0003", 1),
        ("p2040", "t0005", "t0004", "t0004", "p2040", "t0004", 1),
        ("p2040", "t0006", "t0005", "t0005", "p2040", "t0005", 1),
        ("p2040_low", "t0004", "t0006", "t0006", "p2035_low", "t0003", 1),
        ("p2040_low", "t0005", "t0004", "t0004", "p2040_low", "t0004", 1),
        ("p2040_low", "t0006", "t0005", "t0005", "p2040_low", "t0005", 1),
    ]


# A solve (or roll) that starts at a step of one period and ends just before that step in a later period: the last half of
# p2020 and the first half of p2025, on one timeline.
TURN_ATL = {"p2020": P2, "p2025": P1}
TURN_PB = [("p2020", "p2020"), ("p2025", "p2025")]
# The same with two forecasts of p2025 (its label has no steps).
TURN_FORECAST_ATL = {"p2020": P2, "p2025_a": P1[0:], "p2025_b": P1[0:]}
TURN_FORECAST_PB = [("p2020", "p2020"), ("p2025", "p2025"), ("p2025", "p2025_a"), ("p2025", "p2025_b")]
TURN_FORECAST_SBTB = [("p2025_a", "a"), ("p2025_b", "b"), ("p2020", "a")]


def _first_steps(rows) -> dict[str, tuple]:
    """``{period: (step, period and step before it, jump)}`` of each period's first row."""
    out: dict[str, tuple] = {}
    for d, t, _t_prev, _t_in_timeset, d_prev, t_prev, jump in rows:
        out.setdefault(d, (t, d_prev, t_prev, jump))
    return out


def test_make_step_jump_the_last_step_of_a_solve_is_never_just_before_its_first() -> None:
    """p2020 t0004 closes on p2025 t0003: one position earlier on the timeline, and the end of the solve.  Before, the jump
    was 3 - 2 = 1, as for a step that follows.  p2025 t0001 is 0 - 5 from p2020 t0006."""
    rows = make_step_jump(TURN_ATL, TURN_PB, [])
    assert _first_steps(rows) == {"p2020": ("t0004", "p2025", "t0003", 0), "p2025": ("t0001", "p2020", "t0006", -5)}
    assert [r[6] for r in rows] == [0, 1, 1, -5, 1, 1]


def test_make_step_jump_never_follows_the_last_step_of_a_forecast() -> None:
    """The first period closes on the last forecast period: one position earlier on the timeline, and the end of the solve."""
    assert _first_steps(make_step_jump(TURN_FORECAST_ATL, TURN_FORECAST_PB, TURN_FORECAST_SBTB)) == {
        "p2020": ("t0004", "p2025_b", "t0003", 0),
        "p2025_a": ("t0001", "p2020", "t0006", -5), "p2025_b": ("t0001", "p2020", "t0006", -5)}


# ---------------------------------------------------------------------------
# dtttdt_with_jump_from_source (stub provider + stub source)
# ---------------------------------------------------------------------------


class StubProvider:
    """Minimal FlexDataProvider stand-in (has/get by canonical key)."""

    def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
        self.frames = frames

    def has(self, key: str) -> bool:
        return key in self.frames

    def get(self, key: str) -> pl.DataFrame:
        return self.frames[key]


class StubSource:
    """InputSource stub — only timeline.timestep_duration is consulted."""

    def __init__(self, tl_frame: pl.DataFrame) -> None:
        self._tl = tl_frame

    def parameter(self, entity_class: str,
                  parameter_name: str) -> pl.DataFrame:
        if (entity_class, parameter_name) == (
            "timeline", "timestep_duration",
        ):
            return self._tl
        raise KeyError((entity_class, parameter_name))

    def entities(self, entity_class: str) -> pl.DataFrame:
        raise KeyError(entity_class)


TL = pl.DataFrame({
    "name": ["y6h"] * 6,
    "t": [f"t{i:04d}" for i in range(1, 7)],
    "value": [1.0] * 6,
})

# ``workdir`` only keys the provider lookups; no disk access happens.
WD = Path("/nonexistent_workdir_for_stub_provider")


def _frames(steps_rows, piu_rows, pb_rows, sbtb_rows):
    return {
        "solve_data/steps_in_use": pl.DataFrame(
            {"period": [r[0] for r in steps_rows],
             "step": [r[1] for r in steps_rows],
             "step_duration": [1.0] * len(steps_rows)}),
        "solve_data/period_in_use_set": pl.DataFrame(
            {"period": piu_rows}),
        "solve_data/period__branch": pl.DataFrame(
            {"period": [r[0] for r in pb_rows],
             "branch": [r[1] for r in pb_rows]},
            schema={"period": pl.Utf8, "branch": pl.Utf8}),
        "solve_data/solve_branch__time_branch": pl.DataFrame(
            {"period": [r[0] for r in sbtb_rows],
             "branch": [r[1] for r in sbtb_rows]},
            schema={"period": pl.Utf8, "branch": pl.Utf8}),
    }


def _steps(atl):
    return [(p, e.timestep) for p, entries in atl.items() for e in entries]


def _lags(*args, **kwargs) -> pl.DataFrame:
    """The ``dtttdt`` lag frame without its ``jump`` column."""
    return dtttdt_with_jump_from_source(*args, **kwargs).drop("jump")


def test_dtttdt_deterministic_two_period_byte_parity() -> None:
    """The rows of ``make_step_jump`` (step_previous.csv) on the same shape: a period's first step has
    ``t_previous`` = the period's own last step (cyclic within the period), and the cross-period predecessor only in
    ``d_previous`` / ``t_previous_within_solve``.  Before, the first-of-period ``t_previous`` was the previous
    period's last step (t0006 at p2035 t0001, t0003 at p2040 t0004)."""
    frames = _frames(_steps(DET_ATL), ["p2035", "p2040"], DET_PB, DET_SBTB)
    df = _lags(StubSource(TL), "det", WD,
                            provider=StubProvider(frames))
    assert df.rows() == [r[:6] for r in make_step_jump(DET_ATL, DET_PB, DET_SBTB)]
    # All seven columns, the jump too: the frame with the jump is the CSV step_previous row for row.
    with_jump = dtttdt_with_jump_from_source(StubSource(TL), "det", WD, provider=StubProvider(frames))
    assert with_jump.rows() == make_step_jump(DET_ATL, DET_PB, DET_SBTB)
    assert df.rows() == [
        ("p2035", "t0001", "t0003", "t0003", "p2040", "t0006"),
        ("p2035", "t0002", "t0001", "t0001", "p2035", "t0001"),
        ("p2035", "t0003", "t0002", "t0002", "p2035", "t0002"),
        ("p2040", "t0004", "t0006", "t0006", "p2035", "t0003"),
        ("p2040", "t0005", "t0004", "t0004", "p2040", "t0004"),
        ("p2040", "t0006", "t0005", "t0005", "p2040", "t0005"),
    ]


def test_dtttdt_single_period_stochastic_byte_parity() -> None:
    """Captured from PRE-change HEAD — branch periods self-wrap.  The
    period label period1 is in period_in_use_set but has no steps (no
    dispatch), so it has no rows.  (Frame is sorted d, t — Utf8
    lexicographic.)"""
    piu = ["period1", "period1_upper", "period1_lower", "period1_mid"]
    frames = _frames(_steps({k: v for k, v in SP_ATL.items() if k != "period1"}), piu, SP_PB, SP_SBTB)
    df = _lags(StubSource(TL), "sp", WD,
                            provider=StubProvider(frames))
    assert df.rows() == [
        ("period1_lower", "t0001", "t0003", "t0003",
         "period1_lower", "t0003"),
        ("period1_lower", "t0002", "t0001", "t0001",
         "period1_lower", "t0001"),
        ("period1_lower", "t0003", "t0002", "t0002",
         "period1_lower", "t0002"),
        ("period1_mid", "t0001", "t0003", "t0003",
         "period1_mid", "t0003"),
        ("period1_mid", "t0002", "t0001", "t0001",
         "period1_mid", "t0001"),
        ("period1_mid", "t0003", "t0002", "t0002",
         "period1_mid", "t0002"),
        ("period1_upper", "t0001", "t0003", "t0003",
         "period1_upper", "t0003"),
        ("period1_upper", "t0002", "t0001", "t0001",
         "period1_upper", "t0001"),
        ("period1_upper", "t0003", "t0002", "t0002",
         "period1_upper", "t0002"),
    ]


def test_dtttdt_multi_period_stochastic_continuation() -> None:
    """§4 hand-derived (DEFECT PIN): pre-fix, p2040_low self-wrapped
    (``wrap_period = period``) and p2040 wrapped to the positional
    previous ``p2035_low`` (the last fan member of p2035)."""
    piu = ["p2035", "p2035_low", "p2040", "p2040_low"]
    frames = _frames(_steps({k: v for k, v in MP_ATL.items() if k not in ("p2035", "p2040")}),
                     piu, MP_PB, MP_SBTB)
    df = _lags(StubSource(TL), "mp", WD,
                            provider=StubProvider(frames))
    # The period labels p2035 / p2040 have no steps, so no rows.
    assert df.rows() == [
        ("p2035_low", "t0001", "t0003", "t0003", "p2035_low", "t0003"),
        ("p2035_low", "t0002", "t0001", "t0001", "p2035_low", "t0001"),
        ("p2035_low", "t0003", "t0002", "t0002", "p2035_low", "t0002"),
        # t_previous: p2040_low's own last step, as make_step_jump (the cross-period link is in the last two).
        ("p2040_low", "t0004", "t0006", "t0006", "p2035_low", "t0003"),
        ("p2040_low", "t0005", "t0004", "t0004", "p2040_low", "t0004"),
        ("p2040_low", "t0006", "t0005", "t0005", "p2040_low", "t0005"),
    ]


def test_dtttdt_midhorizon_branches_link_to_pre_reveal_period_without_the_period_label() -> None:
    """A mid-horizon fan whose period label p2040 has no steps: every branch copy's first step continues from
    the pre-reveal period p2035's last step (the mirror of make_step_jump), also the copy whose time-branch owns
    no pre-reveal period."""
    atl = {"p2035": P1, "p2040_high": P2[0:], "p2040_low": P2[0:]}
    pb = [("p2035", "p2035"), ("p2040", "p2040"), ("p2040", "p2040_high"), ("p2040", "p2040_low")]
    sbtb = [("p2040_high", "high"), ("p2040_low", "low"), ("p2035", "high")]
    frames = _frames(_steps(atl), ["p2035", "p2040", "p2040_high", "p2040_low"], pb, sbtb)
    df = _lags(StubSource(TL), "mh", WD, provider=StubProvider(frames))
    first = {(r[0], r[1]): r for r in df.rows() if r[1] == "t0004"}
    for branch in ("p2040_high", "p2040_low"):
        assert first[(branch, "t0004")][4:] == ("p2035", "t0003"), branch
    assert ("p2040", "t0004") not in first


def test_dtttdt_raises_when_time_branch_map_missing() -> None:
    """Failure semantics (round-2 review correction 3a): branch periods
    declared in period__branch but no solve_branch__time_branch frame →
    RAISE, never silently self-wrap (that would reintroduce the silent
    truncation bug)."""
    piu = ["p2035", "p2035_low", "p2040", "p2040_low"]
    frames = _frames(_steps(MP_ATL), piu, MP_PB, MP_SBTB)
    del frames["solve_data/solve_branch__time_branch"]
    with pytest.raises(ValueError, match="solve_branch__time_branch"):
        _lags(StubSource(TL), "mp", WD,
                           provider=StubProvider(frames))


@pytest.mark.parametrize("hours", [
    pytest.param(None, id="positions"),
    # Without the timeline of the solve, a step follows the one that ends where it starts.  t0001-t0003 end at 6 h.
    pytest.param((2.0, 2.0, 2.0, 1.0, 1.0, 1.0), id="hours_of_unequal_steps"),
])
@pytest.mark.parametrize(("atl", "pb", "sbtb", "last"), [
    pytest.param(TURN_ATL, TURN_PB, [], "p2025", id="periods"),
    pytest.param(TURN_FORECAST_ATL, TURN_FORECAST_PB, TURN_FORECAST_SBTB, "p2025_b", id="forecasts"),
])
def test_dtttdt_the_last_step_of_a_solve_is_never_just_before_its_first(atl, pb, sbtb, last, hours) -> None:
    """As make_step_jump: p2020 t0004 closes on the last step t0003 of the solve with the jump 0, not 1."""
    timeline, lengths = TL, None
    if hours is not None:
        timeline = TL.with_columns(pl.Series("value", hours))
        of_step = dict(zip(TL["t"], hours))
        lengths = Param(("d", "t"), pl.DataFrame([(d, t, of_step[t]) for d, t in _steps(atl)],
                                                 schema=["d", "t", "value"], orient="row"))
    rows = dtttdt_with_jump_from_source(
        StubSource(timeline), "turn", WD, provider=StubProvider(_frames(_steps(atl), list(atl), pb, sbtb)),
        step_duration=lengths).rows()
    first = _first_steps(rows)
    assert first.pop("p2020") == ("t0004", last, "t0003", 0)
    assert first == {d: ("t0001", "p2020", "t0006", -5) for d in atl if d != "p2020"}
    assert rows == make_step_jump(atl, pb, sbtb)


def test_no_minimum_time_is_cut_short_where_a_solve_begins() -> None:
    """W-0504 is for a solve that begins just after a step of its rolling solve that handed it nothing.  The rolling solve
    has p2020 t0004-t0006 and p2025 t0001-t0003.  Before, its first roll (p2020) had the warning, for p2025 t0003, which comes
    later.  A roll that begins at t0005 without what came before it has the warning."""
    from flextool.engine.preprocess.emit._solve_writers import derive_roll_first_step_link
    from flextool.engine.preprocess.params._mintime import cut_short_lookback_warnings

    complete = make_step_jump(TURN_ATL, TURN_PB, [])

    def warnings(roll: dict) -> list[str]:
        dt = pl.DataFrame(_steps(roll), schema=["d", "t"], orient="row")
        return cut_short_lookback_warnings({"min_uptime": [("plant", 4.0)]}, dt, derive_roll_first_step_link(roll, complete),
                                           None, "roll")

    assert warnings({"p2020": P2}) == []
    assert len(warnings({"p2020": P2[1:]})) == 1


# ---------------------------------------------------------------------------
# A split realization roll: the label holds the jump, its branch periods the rest of the horizon
# ---------------------------------------------------------------------------

SPLIT_ATL = {"p": P1[:2], "p_b": _ats([("t0003", 2), ("t0004", 3)]), "p_c": _ats([("t0003", 2), ("t0004", 3)])}
SPLIT_PB = [("p", "p"), ("p", "p_b"), ("p", "p_c")]
SPLIT_SBTB = [("p_b", "b"), ("p_c", "c"), ("p", "r")]


def test_split_roll_lags_agree_on_both_paths() -> None:
    """Label p t0001-t0002, branch periods p_b / p_c t0003-t0004.

    Hand-derived (make_step_jump): each branch's first step continues from the label's last jump step (p, t0002),
    jump 1; the label's first step keeps the first-period wrap to the last key's last step (p_c, t0004), jump
    0 − 3; every first step's t_previous / t_previous_within_timeset is the period's own last step.  After the
    null (null_split_dtttdt) those two columns are null at (p, t0001), (p_b, t0003), (p_c, t0003), and the mirror
    dtttdt_with_jump_from_source (the non-synthetic path, apply_derived_e) gives the same frame: its own placeholders at
    those cells (the cross-period predecessor, a pre-existing divergence) are nulled too."""
    from flextool.engine.preprocess._step_relations import null_split_dtttdt

    rows = make_step_jump(SPLIT_ATL, SPLIT_PB, SPLIT_SBTB)
    assert rows == [
        ("p", "t0001", "t0002", "t0002", "p_c", "t0004", -3),
        ("p", "t0002", "t0001", "t0001", "p", "t0001", 1),
        ("p_b", "t0003", "t0004", "t0004", "p", "t0002", 1),
        ("p_b", "t0004", "t0003", "t0003", "p_b", "t0003", 1),
        ("p_c", "t0003", "t0004", "t0004", "p", "t0002", 1),
        ("p_c", "t0004", "t0003", "t0003", "p_c", "t0003", 1),
    ]
    pb = pl.DataFrame({"d": [a for a, _ in SPLIT_PB], "b": [b for _, b in SPLIT_PB]})
    cols = ["d", "t", "t_previous", "t_previous_within_timeset", "d_previous", "t_previous_within_solve"]
    dt = pl.DataFrame([r[:2] for r in rows], schema=["d", "t"], orient="row")   # the roll's steps in solve order
    seed = null_split_dtttdt(pl.DataFrame([r[:6] for r in rows], schema=cols, orient="row"), pb, dt)
    frames = _frames(_steps(SPLIT_ATL), ["p", "p_b", "p_c"], SPLIT_PB, SPLIT_SBTB)
    mirror = null_split_dtttdt(_lags(StubSource(TL), "split", WD, provider=StubProvider(frames)), pb,
                               dt)
    expected = [
        ("p", "t0001", None, None, "p_c", "t0004"),
        ("p", "t0002", "t0001", "t0001", "p", "t0001"),
        ("p_b", "t0003", None, None, "p", "t0002"),
        ("p_b", "t0004", "t0003", "t0003", "p_b", "t0003"),
        ("p_c", "t0003", None, None, "p", "t0002"),
        ("p_c", "t0004", "t0003", "t0003", "p_c", "t0003"),
    ]
    assert seed.rows() == expected
    assert mirror.select(cols).rows() == expected
