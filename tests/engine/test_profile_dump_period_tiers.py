"""The run's ``solve_data/pdtProfile`` frame holds the profile values the LP used, period tiers included (item 222).

The emitted seed (``emit._period_params.derive_pdtProfile_vectorized``) folds only the stochastic, time and scalar
tiers: a period map, an unnamed map keyed by periods and a period x time map got 0 there, and ``--csv-dump`` (which
writes the Provider's frames, ``snapshot_processed_inputs``) showed 0 although the LP used the cascade's value
(``params._profiles.apply_profile_cascade``).  After the cascade the frame carries the cascade's values.

Three upper-limit profiles on ``coal_plant`` -> west (``tests.json`` chain init / west / coal, period p2020):
``by_period`` {p2020: 0.3, p2025: 0.7} labelled ``period``, ``by_period_unnamed`` {p2020: 0.2, p2025: 0.4} without an
index name, and ``by_period_time`` {p2020: {t: 0.01 · k}} for the k-th step t.  Expected in p2020: 0.3, 0.2 and
0.01 · k at every step of the solve.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import TIMESTEPS, b64, make_db, run

pytestmark = pytest.mark.solver


def _map(data: dict, index_name: str | None = "period") -> dict:
    out = {"type": "map", "index_type": "str", "data": [[k, v] for k, v in data.items()]}
    if index_name is not None:
        out["index_name"] = index_name
    return out


_PT = {t: round(0.01 * k, 6) for k, t in enumerate(TIMESTEPS, start=1)}
_PROFILES = {
    "by_period": _map({"p2020": 0.3, "p2025": 0.7}),
    "by_period_unnamed": _map({"p2020": 0.2, "p2025": 0.4}, None),
    "by_period_time": _map({"p2020": _map(_PT, "time")}),
}


def test_pdt_profile_frame_holds_the_cascade_values(tmp_path_factory) -> None:
    ents, vals = [], []
    for name, value in _PROFILES.items():
        ents += [["profile", name, None], ["unit__node__profile", ["coal_plant", "west", name], None]]
        vals += [["profile", name, "profile", b64(value, "map")],
                 ["unit__node__profile", ["coal_plant", "west", name], "profile_method", b64("upper_limit", "str")]]
    url, scen = make_db(tmp_path_factory, alt="pdt_tiers", values=vals, base_chain=["init", "west", "coal"],
                        entities=ents)
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    frame = step.flex_data_provider.get("solve_data/pdtProfile")
    got = {(f, t): float(v) for f, d, t, v in frame.select("profile", "period", "time", "value").iter_rows()
           if f in _PROFILES and d == "p2020"}
    steps = sorted({t for _f, t in got})
    assert steps, "no p2020 rows"
    want = {**{("by_period", t): 0.3 for t in steps}, **{("by_period_unnamed", t): 0.2 for t in steps},
            **{("by_period_time", t): _PT[t] for t in steps}}
    assert got == pytest.approx(want)
    # The frame agrees with what the LP read.
    lp = {(f, t): v for f, d, t, v in step.flex_data.p_profile_value.frame.select(
        pl.col("f").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8), "value").iter_rows()
        if f in _PROFILES and d == "p2020"}
    assert lp == pytest.approx(want)
