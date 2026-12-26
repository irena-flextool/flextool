"""Regression: ``co2_realized_increment`` must read the
unitsize param off whichever entity axis it carries.

``p_all_entity_unitsize`` is keyed on the entity-union axis ``e``
(unit ∪ node ∪ connection); ``p_unitsize`` is keyed on the process
axis ``p``.  The accumulator prefers ``p_all_entity_unitsize`` and
used to ``.select(pl.col("p"))`` unconditionally — which raised
``ColumnNotFoundError: unable to find column "p"; valid columns:
["e","value"]`` for every model that actually reaches this code path
(an active ``co2_method=cumulative`` cap on a rolling solve).  No shipped
fixture used ``co2_method=cumulative``, so the bug was latent from the v4
root until a real production model exercised it.

This test crafts the minimal frames that drive the emission branch and
hand-checks the resulting realized-CO2 tonnage, with the unitsize
delivered on the ``e`` axis (fails before the fix, passes after), and its
sum with what earlier solves realized (``add_totals``, the fold of the
run's realized timeline).
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
from polar_high import Param

from flextool.engine.preprocess.emit._co2_accumulators import co2_realized_increment
from flextool.engine.solve._realized_timeline import add_totals


class _Provider:
    """Minimal Provider stub: ``has`` / ``get`` over a dict of frames."""

    def __init__(self, frames: dict[str, pl.DataFrame]) -> None:
        self._frames = frames

    def has(self, key: str) -> bool:
        return key in self._frames

    def get(self, key: str):
        return self._frames.get(key)


class _Sol:
    """Minimal solution stub exposing ``_vars`` and ``value``."""

    def __init__(self, v_flow: pl.DataFrame) -> None:
        self._vars = {"v_flow": object()}
        self._v_flow = v_flow

    def value(self, name: str):
        return self._v_flow if name == "v_flow" else None


def _flex_data(*, unitsize_axis: str) -> SimpleNamespace:
    """FlexData stub carrying exactly the attributes the emission branch
    of the accumulator reads.

    ``unitsize_axis`` selects which carrier (and hence which axis column)
    delivers the per-process unitsize:
      * ``"e"`` → ``p_all_entity_unitsize`` (entity-union axis) — the
        path that crashed.
      * ``"p"`` → ``p_unitsize`` (process axis).
    """
    fd = SimpleNamespace()
    # Realized (d, t) — uniform-weighted single step.
    fd.realized_dispatch = pl.DataFrame(
        {"period": ["p1"], "step": ["t1"]}
    )
    fd.p_step_duration = Param(
        ("d", "t"),
        pl.DataFrame({"d": ["p1"], "t": ["t1"], "value": [2.0]}),
    )
    fd.p_timestep_weight = Param(
        ("d", "t"),
        pl.DataFrame({"d": ["p1"], "t": ["t1"], "value": [1.0]}),
    )
    # noEff process u1: source=coal_node (a CO2 node), sink=elec.
    fd.process_source_sink_noEff = pl.DataFrame(
        {"p": ["u1"], "source": ["coal_node"], "sink": ["elec"]}
    )
    fd.process_source_sink_eff = None
    fd.process_unit = pl.DataFrame({"p": ["u1"]})
    fd.process_min_load_eff = None
    fd.p_co2_content = Param(
        ("c",), pl.DataFrame({"c": ["coal"], "value": [100.0]})
    )
    fd.p_slope = None
    fd.p_process_source_conversion_flow_coeff = None
    fd.p_process_sink_conversion_flow_coeff = None
    fd.group_node = pl.DataFrame({"g": ["cap_grp"], "n": ["coal_node"]})
    # co2_max_cumulative's weight of a realized tonne: years_represented / period_share = 5 / 0.25 = 20.
    fd.p_period_share = Param(("d",), pl.DataFrame({"d": ["p1"], "value": [0.25]}))
    fd.p_years_represented_d = Param(("d",), pl.DataFrame({"d": ["p1"], "value": [5.0]}))

    if unitsize_axis == "e":
        # The carrier that crashed: keyed on the entity-union axis ``e``.
        fd.p_all_entity_unitsize = Param(
            ("e",), pl.DataFrame({"e": ["u1"], "value": [5.0]})
        )
        fd.p_unitsize = None
    else:
        fd.p_all_entity_unitsize = None
        fd.p_unitsize = Param(
            ("p",), pl.DataFrame({"p": ["u1"], "value": [5.0]})
        )
    return fd


def _provider() -> _Provider:
    return _Provider({
        "input/group__co2_method": pl.DataFrame(
            {"group": ["cap_grp"], "co2_method": ["cumulative"]}
        ),
        "solve_data/commodity_node_co2": pl.DataFrame(
            {"commodity": ["coal"], "node": ["coal_node"]}
        ),
    })


def _v_flow() -> pl.DataFrame:
    return pl.DataFrame({
        "p": ["u1"],
        "source": ["coal_node"],
        "sink": ["elec"],
        "d": ["p1"],
        "t": ["t1"],
        "value": [10.0],
    })


# Hand calc (emission branch, noEff → slope=coeff=1):
#   content * value * us * dur * rpw
#   = 100 * 10 * 5 * 2 * 1 = 10000.0 tonnes
# (co2_content is already CO2 tons per MWh, docs/reference/commodities.md -- no further unit conversion; a
# stray /1000 here used to undercount a thousandfold against what the LP's own co2_max_annual /
# co2_max_cumulative / co2_price_eff rows count directly, #38.)
_EXPECTED_TONNES = 10000.0
# In co2_max_cumulative's units: 10000 t · years_represented 5 / period_share 0.25.
_EXPECTED_REPRESENTED = 200000.0


@pytest.mark.parametrize("unitsize_axis", ["e", "p"])
def test_accumulator_reads_unitsize_off_either_axis(
    unitsize_axis: str, tmp_path
) -> None:
    out = co2_realized_increment(
        _flex_data(unitsize_axis=unitsize_axis),
        _Sol(_v_flow()),
        work_folder=tmp_path,
        provider=_provider(),
    )
    assert out.columns == ["group", "period", "value", "represented"]
    assert out.height == 1
    row = out.row(0, named=True)
    assert row["group"] == "cap_grp"
    assert row["period"] == "p1"
    assert row["value"] == pytest.approx(
        _EXPECTED_TONNES, rel=1e-12
    )
    assert row["represented"] == pytest.approx(
        _EXPECTED_REPRESENTED, rel=1e-12
    )


def test_accumulator_carries_prior_cumulative(tmp_path) -> None:
    """The solve's tonnes add to what earlier solves realized (3.5 t, 70 represented)."""
    prior = pl.DataFrame({
        "group": ["cap_grp"], "period": ["p1"], "value": [3.5], "represented": [70.0],
    })
    own = co2_realized_increment(_flex_data(unitsize_axis="e"), _Sol(_v_flow()), work_folder=tmp_path,
                                 provider=_provider())
    row = add_totals("co2", [prior, own]).row(0, named=True)
    assert row["value"] == pytest.approx(
        _EXPECTED_TONNES + 3.5, rel=1e-12
    )
    assert row["represented"] == pytest.approx(
        _EXPECTED_REPRESENTED + 70.0, rel=1e-12
    )


def test_accumulator_prior_without_represented_stays_unknown(tmp_path) -> None:
    """Earlier tonnes without a represented value (a period the realizing solve had no period share for) leave the
    co2_max_cumulative-weighted sum unknown (null) instead of counting them as 0 or as raw tonnes."""
    prior = pl.DataFrame({"group": ["cap_grp"], "period": ["p1"], "value": [3.5], "represented": [None]},
                         schema_overrides={"represented": pl.Float64})
    own = co2_realized_increment(_flex_data(unitsize_axis="e"), _Sol(_v_flow()), work_folder=tmp_path,
                                 provider=_provider())
    row = add_totals("co2", [prior, own]).row(0, named=True)
    assert row["value"] == pytest.approx(_EXPECTED_TONNES + 3.5, rel=1e-12)
    assert row["represented"] is None
