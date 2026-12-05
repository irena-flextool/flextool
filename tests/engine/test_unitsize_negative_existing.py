"""The unit size of an entity whose ``existing`` is negative in some period (an anti-energy unit).

``unitsize_cascade`` reduces a period map of ``existing`` to its non-zero value of the largest magnitude, sign
kept: ``{p2020: -50, p2025: 0}`` gives -50, as a constant -50 does, so the anti-energy unit keeps its sign-flipped
capacity row (``pd_neg_cap``).  Before, the map was reduced by its max (0) and fell back to 1000, so the unit's
capacity in p2020 became -50 / 1000 units and the solve was infeasible.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.preprocess.params._derived._unitsize import UNITSIZE_DEFAULT, unitsize_cascade
from tests.engine._unit_db import b64, make_db, run, utf8


def _cascade(existing: dict[str, list[float]]) -> dict[str, float]:
    base = pl.LazyFrame({"e": ["a", "b", "c", "d", "none"]})
    ex = pl.LazyFrame([(e, v) for e, vs in existing.items() for v in vs],
                      schema={"e": pl.Utf8, "ex": pl.Float64}, orient="row")
    out = unitsize_cascade(base, None, ex, key="e").collect()
    return dict(out.iter_rows())


def test_cascade_takes_the_largest_magnitude_with_its_sign() -> None:
    got = _cascade({"a": [-50.0, 0.0], "b": [0.0, 30.0, -80.0], "c": [-50.0], "d": [100.0, 200.0]})
    assert got == {"a": -50.0, "b": -80.0, "c": -50.0, "d": 200.0, "none": UNITSIZE_DEFAULT}


def test_cascade_tie_takes_the_positive_value() -> None:
    assert _cascade({"a": [-40.0, 40.0]})["a"] == 40.0


def test_cascade_ignores_empty_and_nan_period_values() -> None:
    """An empty or NaN period value never wins: {None, 100} → 100, {NaN, 50} → 50, {None} → 1000 (no value)."""
    got = _cascade({"a": [None, 100.0], "b": [float("nan"), 50.0], "c": [None]})
    assert (got["a"], got["b"], got["c"]) == (100.0, 50.0, UNITSIZE_DEFAULT)


_CHAIN = ["init", "west", "coal", "anti_energy_plant"]


def _pmap(values: dict) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[k, v] for k, v in values.items()]}, "map")


@pytest.mark.solver
def test_negative_existing_map_solves_as_the_constant(tmp_path_factory) -> None:
    """``anti_energy_plant`` (west -> anti_energy_market, efficiency 0.5) with ``existing`` {p2020: -50, p2025: 0}
    solves to the objective of the constant -50 (the model holds p2020 only), with unit size -50 and the p2020
    capacity in the sign-flipped row."""
    const = run(tmp_path_factory, *make_db(tmp_path_factory, alt="ae_const", values=[], base_chain=_CHAIN))
    url, scen = make_db(tmp_path_factory, alt="ae_map", base_chain=_CHAIN, values=[
        ["unit", "anti_energy_plant", "existing", _pmap({"p2020": -50.0, "p2025": 0.0})]])
    mapped = run(tmp_path_factory, url, scen)
    for steps in (const, mapped):
        fd = list(steps.values())[-1].flex_data
        us = utf8(fd.p_unitsize.frame).filter(pl.col("p") == "anti_energy_plant")["value"][0]
        assert us == -50.0
        assert "anti_energy_plant" in utf8(fd.pd_neg_cap)["p"].to_list()
    obj = [list(s.values())[-1].solution.obj for s in (const, mapped)]
    assert obj[1] == pytest.approx(obj[0], rel=1e-9)
