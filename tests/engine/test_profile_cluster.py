"""Which value a profile has at each step (:mod:`flextool.engine.preprocess.params._profiles`), on in-memory readers.

``p_profile_value`` takes the first of: a stochastic map, a period x time map, a time series, a period map, a constant,
and 0 for a profile without a value.  A map without index names is read by its keys.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._inmemory_reader import InMemoryReader
from flextool.engine.preprocess.params._profiles import (
    p_profile_value_lf,
    p_profile_value_from_source_v2,
    _classify_profile_rows,
)


def _frames_equal(a: pl.DataFrame | None,
                     b: pl.DataFrame | None,
                     keys: tuple[str, ...]) -> tuple[bool, str | None]:
    """Compare two frames row-set + value (float-tolerant)."""
    if a is None and b is None:
        return True, None
    if a is None:
        return False, f"left None, right {b.height} rows"
    if b is None:
        return False, f"left {a.height} rows, right None"
    if set(a.columns) != set(b.columns):
        return False, f"columns differ: left={a.columns} right={b.columns}"
    if a.height != b.height:
        return False, f"row counts differ: left={a.height} right={b.height}"
    a_sorted = a.sort(by=list(keys))
    b_sorted = b.select(a.columns).sort(by=list(keys))
    if a_sorted.equals(b_sorted):
        return True, None
    val_col = next((c for c in a.columns if c not in keys), None)
    if val_col is None:
        return False, "no value column"
    a_keys = a_sorted.select(list(keys))
    b_keys = b_sorted.select(list(keys))
    if not a_keys.equals(b_keys):
        return False, "key sets differ"
    av = a_sorted[val_col].cast(pl.Float64, strict=False).to_list()
    bv = b_sorted[val_col].cast(pl.Float64, strict=False).to_list()
    max_diff = 0.0
    for x, y in zip(av, bv):
        if x is None or y is None:
            if x != y:
                return False, f"null mismatch: {x} vs {y}"
            continue
        d = abs(x - y)
        if d > max_diff:
            max_diff = d
    av_max = max((abs(x) for x in av if x is not None), default=1.0)
    if max_diff < 1e-7 * max(1.0, av_max):
        return True, None
    return False, f"max abs diff = {max_diff!r}"


# ---------------------------------------------------------------------------
# 5-tier resolution test cases (hand-cooked InMemoryReader fixtures)
# ---------------------------------------------------------------------------


def _make_dt(periods: list[str], times: list[str]) -> pl.DataFrame:
    """Build a ``[d, t]`` cross-product frame for tests."""
    rows = []
    for d in periods:
        for t in times:
            rows.append({"d": d, "t": t})
    return pl.DataFrame(rows)


def test_tier_3_time_axis_only() -> None:
    """Tier 3: time-series profile broadcast across all dispatch periods.

    A profile keyed only by t (no period) should produce one row per
    (period, t) where the value is constant across periods.
    """
    profiles_df = pl.DataFrame({"name": ["wind"]})
    # Profile values are time-axis (1d_map by time).
    pv = pl.DataFrame({
        "name": ["wind", "wind", "wind"],
        "t": ["t01", "t02", "t03"],
        "value": [0.5, 0.7, 0.9],
    })
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1", "d2"], ["t01", "t02", "t03"])
    out = p_profile_value_lf(src, dt).collect().sort(["f", "d", "t"])

    expected = pl.DataFrame({
        "f": ["wind"] * 6,
        "d": ["d1"] * 3 + ["d2"] * 3,
        "t": ["t01", "t02", "t03"] * 2,
        "value": [0.5, 0.7, 0.9, 0.5, 0.7, 0.9],
    }).sort(["f", "d", "t"])
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_tier_4_scalar_profile() -> None:
    """Tier 4: scalar profile broadcast over the full (d, t) grid."""
    profiles_df = pl.DataFrame({"name": ["base"]})
    pv = pl.DataFrame({"name": ["base"], "value": [0.42]})
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1", "d2"], ["t01", "t02"])
    out = p_profile_value_lf(src, dt).collect().sort(["f", "d", "t"])

    expected = pl.DataFrame({
        "f": ["base"] * 4,
        "d": ["d1"] * 2 + ["d2"] * 2,
        "t": ["t01", "t02"] * 2,
        "value": [0.42, 0.42, 0.42, 0.42],
    }).sort(["f", "d", "t"])
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_tier_5_zero_fallback() -> None:
    """Tier 5: profile with no value resolves to 0.0 across (d, t).

    Mirrors flextool's ``write_pdtProfile`` final ``else: 0.0`` branch.
    """
    profiles_df = pl.DataFrame({"name": ["empty_profile"]})
    pv = pl.DataFrame(schema={"name": pl.Utf8, "value": pl.Float64})
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1"], ["t01", "t02"])
    out = p_profile_value_lf(src, dt).collect().sort(["f", "d", "t"])

    expected = pl.DataFrame({
        "f": ["empty_profile"] * 2,
        "d": ["d1", "d1"],
        "t": ["t01", "t02"],
        "value": [0.0, 0.0],
    }).sort(["f", "d", "t"])
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_tier_priority_scalar_overlay_zero() -> None:
    """Tier-priority resolver: scalar (tier 4) wins over the implicit
    tier-5 zero broadcast.  Multiple profiles in entity table — only
    one has a value.
    """
    profiles_df = pl.DataFrame({"name": ["with_val", "no_val"]})
    pv = pl.DataFrame({"name": ["with_val"], "value": [0.3]})
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1"], ["t01", "t02"])
    out = p_profile_value_lf(src, dt).collect().sort(["f", "d", "t"])

    expected = pl.DataFrame({
        "f": ["no_val", "no_val", "with_val", "with_val"],
        "d": ["d1"] * 4,
        "t": ["t01", "t02", "t01", "t02"],
        "value": [0.0, 0.0, 0.3, 0.3],
    }).sort(["f", "d", "t"])
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_tier_priority_time_overlay_scalar() -> None:
    """Tier-priority: time-axis (tier 3) wins over scalar (tier 4)
    when both are present for different profiles.

    Two profiles: one scalar, one time-keyed.  Each picks its own
    tier; cross-contamination must not occur.
    """
    profiles_df = pl.DataFrame({"name": ["s", "t"]})
    # Mixed-shape parameter frames are tricky; the InMemoryReader
    # column-shape fallback only supports a single uniform shape per
    # parameter, so this test uses a uniform 1d_map(t) shape with the
    # scalar profile's value duplicated across t.  For *real* mixed-
    # tier dispatch (per-row Map vs scalar), the SpineDB path takes
    # over via ``_classify_profile_rows``'s typed branch.
    pv = pl.DataFrame({
        "name": ["t", "t", "s", "s"],
        "t": ["t01", "t02", "t01", "t02"],
        "value": [0.5, 0.7, 0.9, 0.9],
    })
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1"], ["t01", "t02"])
    out = p_profile_value_lf(src, dt).collect().sort(["f", "d", "t"])

    expected = pl.DataFrame({
        "f": ["s", "s", "t", "t"],
        "d": ["d1"] * 4,
        "t": ["t01", "t02", "t01", "t02"],
        "value": [0.9, 0.9, 0.5, 0.7],
    }).sort(["f", "d", "t"])
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


# ---------------------------------------------------------------------------
# Param-shaped public boundary
# ---------------------------------------------------------------------------


def test_apply_profile_cascade_param_shape() -> None:
    """``p_profile_value_from_source_v2`` returns a Param tagged
    ``("f", "d", "t")`` or ``None`` when no resolution is possible.
    """
    # No profiles → None.
    profiles_df = pl.DataFrame(schema={"name": pl.Utf8})
    pv = pl.DataFrame(schema={"name": pl.Utf8, "value": pl.Float64})
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    dt = _make_dt(["d1"], ["t01"])
    out = p_profile_value_from_source_v2(src, dt)
    assert out is None

    # One scalar profile → Param.
    profiles_df = pl.DataFrame({"name": ["p"]})
    pv = pl.DataFrame({"name": ["p"], "value": [1.5]})
    src = InMemoryReader(
        entities={"profile": profiles_df},
        parameters={("profile", "profile"): pv},
    )
    out = p_profile_value_from_source_v2(src, dt)
    assert out is not None
    assert out.dims == ("f", "d", "t")
    assert out.frame.height == 1
    assert out.frame["value"][0] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Item 73: the column fallback (``InMemoryReader``) reads a map without an index name (one ``x`` column) by its
# keys, the same rule as a raw Spine value (``_silent_map_tier``) -- never as a stochastic map.
# ---------------------------------------------------------------------------


def _silent_x_source(keys: list[str], values: list[float]) -> InMemoryReader:
    return InMemoryReader(
        entities={"profile": pl.DataFrame({"name": ["wind"]})},
        parameters={("profile", "profile"): pl.DataFrame(
            {"name": ["wind"] * len(keys), "x": keys, "value": values})},
    )


def test_column_fallback_silent_x_period_keys_read_as_period() -> None:
    """{d1: 0.3, d2: 0.4} under ``x`` -> tier ``period``; cell (d, t) = map[d] on every t."""
    src = _silent_x_source(["d1", "d2"], [0.3, 0.4])
    dt = _make_dt(["d1", "d2"], ["t01", "t02"])
    assert _classify_profile_rows(src, dt) == {"wind": "period"}
    out = p_profile_value_lf(src, dt).collect()
    expected = pl.DataFrame({"f": ["wind"] * 4, "d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02"] * 2,
                             "value": [0.3, 0.3, 0.4, 0.4]})
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_column_fallback_silent_x_time_keys_read_as_time() -> None:
    """{t01: 0.5, t02: 0.7} under ``x`` -> tier ``time``; cell (d, t) = map[t] in every period."""
    src = _silent_x_source(["t01", "t02"], [0.5, 0.7])
    dt = _make_dt(["d1", "d2"], ["t01", "t02"])
    assert _classify_profile_rows(src, dt) == {"wind": "time"}
    out = p_profile_value_lf(src, dt).collect()
    expected = pl.DataFrame({"f": ["wind"] * 4, "d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02"] * 2,
                             "value": [0.5, 0.7, 0.5, 0.7]})
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_column_fallback_silent_x_other_solve_periods_read_as_zero() -> None:
    """{d3: 0.3} under ``x`` in a solve of d1 only: no period of this solve -> the profile is 0 here."""
    src = _silent_x_source(["d3"], [0.3])
    dt = _make_dt(["d1"], ["t01"])
    out = p_profile_value_lf(src, dt).collect()
    assert out["value"].to_list() == [0.0]


# ---------------------------------------------------------------------------
# Item 223: a 2-D map whose outer level has no index name (the reader's ``x`` and ``x_2`` / ``t`` columns) is a
# period x time map when its outer keys are periods (item 73's rule); before it was taken for a stochastic map
# and the profile was 0.
# ---------------------------------------------------------------------------


def _silent_2d_source(inner: str) -> InMemoryReader:
    """{d1: {t01: 0.2, t02: 0.4}, d2: {t01: 0.6, t02: 0.8}} under ``x`` and ``inner``."""
    return InMemoryReader(
        entities={"profile": pl.DataFrame({"name": ["wind"]})},
        parameters={("profile", "profile"): pl.DataFrame(
            {"name": ["wind"] * 4, "x": ["d1", "d1", "d2", "d2"], inner: ["t01", "t02", "t01", "t02"],
             "value": [0.2, 0.4, 0.6, 0.8]})},
    )


@pytest.mark.parametrize("inner", ["x_2", "t"])
def test_column_fallback_silent_2d_period_keys_read_as_period_time(inner: str) -> None:
    src = _silent_2d_source(inner)
    dt = _make_dt(["d1", "d2"], ["t01", "t02"])
    assert _classify_profile_rows(src, dt) == {"wind": "period_time"}
    out = p_profile_value_lf(src, dt).collect()
    expected = pl.DataFrame({"f": ["wind"] * 4, "d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02"] * 2,
                             "value": [0.2, 0.4, 0.6, 0.8]})
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff


def test_column_fallback_silent_2d_time_outer_keys_stay_stochastic() -> None:
    """Outer keys that are time steps are no period x time map (the input check stops such a run)."""
    src = InMemoryReader(
        entities={"profile": pl.DataFrame({"name": ["wind"]})},
        parameters={("profile", "profile"): pl.DataFrame(
            {"name": ["wind"] * 2, "x": ["t01", "t02"], "x_2": ["t01", "t02"], "value": [0.2, 0.4]})},
    )
    assert _classify_profile_rows(src, _make_dt(["d1"], ["t01", "t02"])) == {"wind": "stochastic"}


def test_raw_silent_2d_map_tiers() -> None:
    """The raw-value classification (SpineDbReader path): unnamed outer level keyed by periods -> period_time;
    by time steps -> stochastic; a 3-level map stays stochastic."""
    from flextool.engine.preprocess.params._profiles import _tier_for_value
    from flextool.input_data import MapValue

    def Map(keys, values):
        return MapValue("x", "str", keys, values)

    periods, steps = {"p2020"}, {"t0001", "t0002"}
    pt = Map(["p2020"], [Map(["t0001", "t0002"], [0.2, 0.4])])
    assert _tier_for_value(pt, periods, steps) == "period_time"
    assert _tier_for_value(pt) == "stochastic"  # no vocabulary: the pre-item-73 reading
    tt = Map(["t0001"], [Map(["t0001", "t0002"], [0.2, 0.4])])
    assert _tier_for_value(tt, periods, steps) == "stochastic"
    deep = Map(["p2020"], [Map(["t0001"], [Map(["t0001"], [0.2])])])
    assert _tier_for_value(deep, periods, steps) == "stochastic"


def test_column_fallback_period_outer_unnamed_inner_reads_as_period_time() -> None:
    """Outer level labelled ``period``, inner level without an index name: the reader names the inner level ``x``
    (the first unnamed level), so ``x`` is the time step on the rows whose ``period`` is set."""
    src = InMemoryReader(
        entities={"profile": pl.DataFrame({"name": ["wind"]})},
        parameters={("profile", "profile"): pl.DataFrame(
            {"name": ["wind"] * 4, "period": ["d1", "d1", "d2", "d2"], "x": ["t01", "t02", "t01", "t02"],
             "value": [0.2, 0.4, 0.6, 0.8]})},
    )
    dt = _make_dt(["d1", "d2"], ["t01", "t02"])
    assert _classify_profile_rows(src, dt) == {"wind": "period_time"}
    out = p_profile_value_lf(src, dt).collect()
    expected = pl.DataFrame({"f": ["wind"] * 4, "d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02"] * 2,
                             "value": [0.2, 0.4, 0.6, 0.8]})
    eq, diff = _frames_equal(out, expected, ("f", "d", "t"))
    assert eq, diff
