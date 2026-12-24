"""Slice H — §7i seam-calendar identity under branch-copied periods.

The [F2] risk is that a branch order period's ``yr(o)`` (from the
commissioning helper) desyncs from the ``yr_dall`` the availability walk
compares it against.  Both read years through the identical
``_p_years_d_lf`` provider/workdir block, so a fan member period (a
byte-copy of its anchor, carrying the anchor's year) must receive the
EXACT same lag as its anchor.

This is exercised with a branch-copied calendar, given as a solve with branch
periods gets it: the walker provider armed for the solve
(``_invest_apply._FAN_WALK_PROVIDER``) carries ``solve_data/p_years_d``, which
copies each label's year onto its fan members.  ``p2035`` and its fan member
``p2035_low`` share year 15; ``p2040`` / ``p2040_low`` share year 20.  An order at ``p2035_low`` must produce the same commissioning year
and the same alive set as an order at ``p2035`` — proving both landed on
one calendar (a pure variable-value check would not).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess.params._cohorts import invest_alive, invest_cohorts
from flextool.engine.preprocess.params._derived import _invest_apply
from flextool.engine.preprocess.params._existing import commissioning_year_lf
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

# h2020 is HISTORY (not in period_in_use); the two p2035 siblings share
# year 15, the two p2040 siblings share year 20 (branch byte-copies).
VOCAB = ["h2020", "p2035", "p2035_low", "p2040", "p2040_low"]
YEARS = [0.0, 15.0, 15.0, 20.0, 20.0]
PIU = ["p2035", "p2035_low", "p2040", "p2040_low"]


@pytest.fixture(autouse=True)
def _branch_calendar(monkeypatch) -> None:
    """Arm the walker provider as the solve boundary does for a solve with branch periods."""
    provider = FlexDataProvider()
    provider.put("solve_data/p_years_d", pl.DataFrame({"period": VOCAB, "value": YEARS}))
    monkeypatch.setattr(_invest_apply, "_FAN_WALK_PROVIDER", provider)
    monkeypatch.setattr(_invest_apply, "_FAN_WALK_WORKDIR", Path("work"))


class _StubSource:
    def __init__(self, entities, params):
        self._entities = entities
        self._params = params

    def entities(self, entity_class: str) -> pl.DataFrame:
        try:
            return self._entities[entity_class]
        except KeyError:
            raise KeyError(entity_class) from None

    def parameter(self, entity_class: str, name: str) -> pl.DataFrame:
        try:
            return self._params[(entity_class, name)]
        except KeyError:
            raise KeyError((entity_class, name)) from None

    def parameter_default(self, entity_class: str, name: str):
        raise KeyError((entity_class, name))


def _source(method="next_seam", lead=3.0, entity="nuke"):
    return _StubSource(
        {"unit": pl.DataFrame({"name": [entity]})},
        {
            ("unit", "lifetime_method"): pl.DataFrame(
                {"name": [entity], "value": ["reinvest_automatic"]}),
            ("unit", "construction_lead_time"): pl.DataFrame(
                {"name": [entity], "value": [float(lead)]}),
            ("unit", "construction_lead_time_method"): pl.DataFrame(
                {"name": [entity], "value": [method]}),
        })


def _yr_c(src, order):
    out = commissioning_year_lf(
        src, "s", pl.LazyFrame({"e": ["nuke"], "d": [order]}), PIU)
    df = out.collect()
    return df.filter(pl.col("d") == order)["yr_c"][0]


def _alive(src, order):
    ed = pl.DataFrame({"e": ["nuke"], "d": [order]})
    commission_lf = commissioning_year_lf(src, "s", ed.lazy(), PIU)
    # As the per-solve emit calls it: with the solve's workdir and provider.
    _, alive = invest_cohorts(src, "s", ed, PIU, _invest_apply._fan_walk_workdir(),
                              provider=_invest_apply._fan_walk_provider(), commission_lf=commission_lf)
    edd = invest_alive(alive)
    return sorted(edd.filter(pl.col("d_invest") == order)["d"].to_list())


def test_branch_copy_order_gets_same_commissioning_year() -> None:
    """yr(p2035_low) == yr(p2035) == 15 -> identical snapped yr_c."""
    src = _source()
    assert _yr_c(src, "p2035_low") == _yr_c(src, "p2035")


def test_branch_copy_order_gets_same_alive_set() -> None:
    """The alive (order -> available) set for the branch order equals its
    byte-copied anchor's — the calendar-identity guarantee (§7i)."""
    src = _source()
    anchor_alive = _alive(src, "p2035")
    branch_alive = _alive(src, "p2035_low")
    # order yr 15, L=3 -> t*=18, next_seam -> yr_c=20 -> alive p2040 siblings.
    assert branch_alive == anchor_alive == ["p2040", "p2040_low"]
