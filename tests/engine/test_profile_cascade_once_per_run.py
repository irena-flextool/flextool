"""The profile cascade reads the scalar / period / period x time profiles once per run (c8 review R1).

The synthetic path (rolling rolls, nested sub-solves) runs ``apply_profile_cascade`` in every roll with the run's
``SpineDbReader``.  The time tier comes from the per-roll ``pt_profile.csv``; the other tiers read the DB.  They must
unroll only their own profiles (never the long time-series ones) and, like every reader frame, only once per reader:

    rows unrolled per run = rows of the scalar + period + period x time profiles      (independent of #rolls)

The database is the shipped schema with the profiles, built in the pytest tmp dir (never a checked-in ``.sqlite``).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import spinedb_api as api

from flextool.engine import SpineDbReader
from flextool.engine.preprocess.params._profiles import p_profile_value_lf
from tests.db_utils import new_db

T = [f"t{i:04d}" for i in range(1, 25)]
P = ["p2020", "p2025"]
N_TS = 5


def _db(path: Path, profiles: dict) -> str:
    """The URL of a database whose scenario ``s`` has the *profiles* ``{name: value}``."""
    rows = [["profile", name, "profile", value, "Base"] for name, value in profiles.items()]
    return new_db(path, alternatives=["Base"], scenarios=["s"], scenario_alternatives=[["s", "Base"]],
                  entities=[["profile", name] for name in profiles], parameter_values=rows)


@pytest.fixture
def reader(tmp_path) -> SpineDbReader:
    # time series first: they decided the index columns of the old whole-table read
    profiles = {f"ts{n}": api.Map(T, [0.5] * len(T), index_name="time") for n in range(N_TS)}
    profiles["per"] = api.Map(P, [0.2, 0.4], index_name="period")
    profiles["pt"] = api.Map(P, [api.Map(T, [0.3] * len(T), index_name="time") for _ in P], index_name="period")
    profiles["const"] = 0.7
    return SpineDbReader(_db(tmp_path / "profiles.sqlite", profiles), "s")


def _dt() -> pl.DataFrame:
    return pl.DataFrame({"d": [d for d in P for _ in T], "t": [t for _ in P for t in T]})


def _values(lf: pl.LazyFrame) -> dict:
    out = lf.collect().with_columns(pl.col("f", "d", "t").cast(pl.Utf8))
    return {(f, d, t): v for f, d, t, v in out.iter_rows()}


def test_non_time_tiers_unroll_only_their_profiles_once(reader, monkeypatch) -> None:
    unrolled: list[int] = []
    orig = SpineDbReader._unroll_rows

    def spy(self, rows, *args, **kwargs):
        unrolled.append(len(rows))
        return orig(self, rows, *args, **kwargs)

    monkeypatch.setattr(SpineDbReader, "_unroll_rows", spy)
    first = _values(p_profile_value_lf(reader, _dt()))
    # scalar, period and period x time tiers: one profile each; the time tier falls back to the DB (no workdir)
    # and reads the N_TS time series
    assert sorted(unrolled) == [1, 1, 1, N_TS], unrolled
    unrolled.clear()
    for _roll in range(3):
        assert _values(p_profile_value_lf(reader, _dt())) == first
    assert unrolled == [], unrolled  # the reader memoises every frame: no profile is unrolled again

    for d, share in zip(P, [0.2, 0.4]):
        for t in T:
            assert first[("per", d, t)] == pytest.approx(share)
            assert first[("pt", d, t)] == pytest.approx(0.3)
            assert first[("const", d, t)] == pytest.approx(0.7)
            assert first[("ts0", d, t)] == pytest.approx(0.5)


def test_period_profile_next_to_time_series_without_2d(tmp_path) -> None:
    """A period profile next to time-series profiles (no period x time one) reads its values: the period tier no
    longer depends on which entity's shape the whole-table read discovered first."""
    url = _db(tmp_path / "p.sqlite", {
        "ts0": api.Map(T, [0.5] * len(T), index_name="time"), "per": api.Map(P, [0.2, 0.4], index_name="period")})
    got = _values(p_profile_value_lf(SpineDbReader(url, "s"), _dt()))
    assert got[("per", "p2020", "t0001")] == pytest.approx(0.2)
    assert got[("per", "p2025", "t0024")] == pytest.approx(0.4)
    assert got[("ts0", "p2025", "t0024")] == pytest.approx(0.5)


def test_parameter_for_entities_matches_parameter(reader) -> None:
    names = ["per"]
    sub = reader.parameter_for_entities("profile", "profile", names)
    assert sub.columns == ["name", "period", "value"]
    assert sub.sort("period")["value"].to_list() == [0.2, 0.4]
    assert reader.parameter_for_entities("profile", "profile", set(names)) is sub
    whole = reader.parameter("profile", "profile").filter(pl.col("name") == "const")
    assert reader.parameter_for_entities("profile", "profile", ["const"])["value"].to_list() == \
        whole["value"].to_list()
