"""Two reads of the parameter helpers that once fell back to a default: the weights of a timeset, and the years
represented by a roll.  The values are derived by hand from ``tests/fixtures/tests.json``; no solve is run."""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.preprocess.params._derived import p_timestep_weight_from_source
from flextool.engine.preprocess.params._derived._periods import _years_for_period_from_source


def test_p_timestep_weight_non_trivial_on_base_weighted(test_db_url) -> None:
    """``base_weighted`` gives the 48 steps of its timeset the ``timeset_weights`` 0.5, 1.0, 1.5 and 2.0, twelve
    steps each.  The weights are scaled to a mean of 1 over the period: 48 / (12 x 5) = 0.8, so 0.4, 0.8, 1.2 and
    1.6.  Without reading ``timeset_weights`` every weight is the default 1.0."""
    dt = pl.DataFrame({"d": ["p2020"] * 48, "t": [f"t{i:04d}" for i in range(1, 49)]})
    rp = p_timestep_weight_from_source(SpineDbReader(test_db_url, scenario="base_weighted"), dt, "y2020_2day_dispatch")
    assert rp is not None
    weights = rp.frame.sort("t")["value"].to_list()
    assert weights == pytest.approx([0.4] * 12 + [0.8] * 12 + [1.2] * 12 + [1.6] * 12, rel=1e-12)


def test_years_for_period_of_a_roll_read_from_its_parent_solve(test_db_url) -> None:
    """``_years_for_period_from_source`` (source arm): a roll's name (``<parent>_roll_<N>``) has no
    ``years_represented`` of its own; the parent solve's value applies.  ``fullYear_roll`` represents 5 years per
    period, so each period lists five one-year rows, counted on from the previous period (without the parent
    fallback each period would get one row)."""
    periods = ["p2020", "p2025", "p2030", "p2035"]
    out = _years_for_period_from_source(SpineDbReader(test_db_url, scenario="fullYear_roll"),
                                        "dispatch_fullYear_roll_roll_71", periods)
    assert out == {d: [(str(5 * i + k), 1.0) for k in range(5)] for i, d in enumerate(periods)}
