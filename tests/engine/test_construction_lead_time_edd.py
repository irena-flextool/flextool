"""Slice H — construction lead time: availability-walk integration.

Exercises the P2 chain end to end (``commissioning_year_lf`` ->
``period_walk_iterator`` commission injection -> availability filters ->
the investment cohorts' ``invest_alive`` view) against a hand-built source on the design §2.3 uneven
calendar (seams ``S = {0, 5, 8, 20, 21}``: ``years_represented`` 5, 3, 12, 1), without invoking the LP.  Pins:

* §7a deterministic lag — the alive (order -> available) set shifts by the
  snapped commissioning year, per method;
* §7c byte-parity — ``immediate`` / ``L=0`` == no lead time at all;
* §7f lifetime-from-commissioning — a bounded cohort's window is
  ``[yr_c, yr_c + life)``, not ``[yr_c, yr_order + life)``;
* a decision whose rounded start is at or after the end of the horizon is not offered.

The §2.5 [F3] silent-no-lag guard is pinned in
``test_construction_lead_time_guard``.
"""
from __future__ import annotations

import math

import polars as pl
import pytest

from flextool.engine.preprocess.params._cohorts import invest_alive, invest_cohorts
from flextool.engine.preprocess.params._existing import (
    commissioning_year_lf,
    offered_invest_set,
)

PERIODS = ["p1", "p2", "p3", "p4"]
# The periods start at 0, 5, 8 and 20 years; the horizon ends at 21.
YEARS_REPRESENTED = [5.0, 3.0, 12.0, 1.0]


class _StubSource:
    """Minimal source: ``entities`` + ``parameter`` from dicts."""

    def __init__(self, entities: dict[str, pl.DataFrame],
                 params: dict[tuple[str, str], pl.DataFrame]):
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


def _years_df() -> pl.DataFrame:
    return pl.DataFrame({
        "name": ["s"] * len(PERIODS),
        "period": PERIODS,
        "value": YEARS_REPRESENTED,
    })


def _source(*, entity="nuke", lifetime_method="reinvest_automatic",
            life=None, lead=None, method=None) -> _StubSource:
    entities = {"unit": pl.DataFrame({"name": [entity]})}
    params: dict[tuple[str, str], pl.DataFrame] = {
        ("solve", "years_represented"): _years_df(),
        ("unit", "lifetime_method"): pl.DataFrame(
            {"name": [entity], "value": [lifetime_method]}),
    }
    if life is not None:
        params[("unit", "lifetime_technical")] = pl.DataFrame(
            {"name": [entity], "value": [float(life)]})
    if lead is not None:
        params[("unit", "construction_lead_time")] = pl.DataFrame(
            {"name": [entity], "value": [float(lead)]})
    if method is not None:
        params[("unit", "construction_lead_time_method")] = pl.DataFrame(
            {"name": [entity], "value": [method]})
    return _StubSource(entities, params)


def _alive(source, order="p1", entity="nuke"):
    """Alive periods of the investment (entity, order), with the lag
    threaded through commissioning_year_lf exactly as the derive site does."""
    ed_invest = pl.DataFrame({"e": [entity], "d": [order]})
    commission_lf = commissioning_year_lf(
        source, "s", ed_invest.lazy(), PERIODS)
    _, alive = invest_cohorts(
        source, "s", ed_invest, PERIODS, commission_lf=commission_lf)
    edd = invest_alive(alive)
    return sorted(edd.filter(pl.col("d_invest") == order)["d"].to_list())


# --- §7a deterministic lag (reinvest_automatic — lower bound only) ------

def test_no_lead_time_alive_from_order() -> None:
    """No lead time -> capacity alive from the order period (p1..p4)."""
    assert _alive(_source(lead=None, method=None)) == PERIODS


@pytest.mark.parametrize("method,expected", [
    # order p1 (yr 0), L=6 -> t*=6.  previous/closest -> c=5 (p2,p3,p4);
    # next -> c=8 (p3,p4).
    ("previous_seam", ["p2", "p3", "p4"]),
    ("closest_seam", ["p2", "p3", "p4"]),
    ("next_seam", ["p3", "p4"]),
])
def test_lag_shifts_alive_set_per_method(method, expected) -> None:
    assert _alive(_source(lead=6.0, method=method)) == expected


def test_immediate_is_byte_parity_with_no_lead() -> None:
    """§7c — explicit immediate (even with L>0) == no lead time at all."""
    lagged = _alive(_source(lead=6.0, method="immediate"))
    base = _alive(_source(lead=None, method=None))
    assert lagged == base == PERIODS


def test_zero_lead_is_byte_parity() -> None:
    """§7c — L=0 with a method still resolves to immediate -> no shift."""
    assert _alive(_source(lead=0.0, method="closest_seam")) == PERIODS


def test_default_method_is_closest_seam() -> None:
    """L>0, no explicit method -> closest_seam -> c=5 (p2,p3,p4)."""
    assert _alive(_source(lead=6.0, method=None)) == ["p2", "p3", "p4"]


# --- §7f lifetime-from-commissioning (bounded cohort) -------------------

def test_lifetime_from_commissioning_bounded_cohort() -> None:
    """reinvest_choice, L=6 next_seam (c=8), life=15: alive [8, 23) ->
    p3 (8), p4 (20) — NOT [8, 15) (which would truncate to p3 only) and
    NOT [0, 15) (lifetime-from-order, no lag)."""
    src = _source(lifetime_method="reinvest_choice", life=15.0,
                  lead=6.0, method="next_seam")
    assert _alive(src) == ["p3", "p4"]


def test_bounded_cohort_no_lag_control() -> None:
    """Same bounded cohort with no lead time: alive [0, 15) -> p1, p2, p3
    (yr 0/5/8 < 15; p4 yr 20 expired).  Proves the lag is what moves the
    window in the test above."""
    src = _source(lifetime_method="reinvest_choice", life=15.0)
    assert _alive(src) == ["p1", "p2", "p3"]


# --- decisions starting after the horizon are not offered ---------------

def _commission(src, orders):
    return commissioning_year_lf(
        src, "s", pl.LazyFrame({"e": ["nuke"] * len(orders), "d": orders}), PERIODS)


def _with_years_represented(src):
    """p4 lasts 5 years instead of 1: the periods still start at 0, 5, 8 and 20; the horizon ends at 25."""
    src._params[("solve", "years_represented")] = pl.DataFrame(
        {"name": ["s"] * 4, "period": PERIODS, "value": [5.0, 3.0, 12.0, 5.0]})
    return src


def test_start_after_horizon_is_not_offered() -> None:
    """Horizon end 25 (p4 starts at 20 and lasts 5 years).  L=15, next_seam: the p3 decision (yr 8, t* = 23)
    rounds to the horizon end, so its capacity never operates and it is not offered; the p1 decision (t* = 15)
    rounds to p4 (20) and is offered.  closest_seam gives the same: |23 - 20| = 3 > |25 - 23| = 2, so p3 rounds to
    the horizon end."""
    for method in ("next_seam", "closest_seam"):
        src = _with_years_represented(_source(lead=15.0, method=method))
        commission_lf = _commission(src, ["p1", "p3"])
        ed = pl.DataFrame({"e": ["nuke", "nuke"], "d": ["p1", "p3"]})
        offered, late = offered_invest_set(ed, commission_lf)
        assert offered["d"].to_list() == ["p1"], method
        assert late["d"].to_list() == ["p3"], method
        assert math.isinf(late["yr_c_run"][0])


def test_previous_seam_start_inside_horizon_is_offered() -> None:
    """The same p3 decision with previous_seam rounds t* = 23 down to p4 (20): offered."""
    src = _with_years_represented(_source(lead=15.0, method="previous_seam"))
    commission_lf = _commission(src, ["p3"])
    offered, late = offered_invest_set(pl.DataFrame({"e": ["nuke"], "d": ["p3"]}), commission_lf)
    assert offered["d"].to_list() == ["p3"]
    assert late is None
    row = commission_lf.collect().row(0, named=True)
    assert (row["yr_c"], row["d_c"]) == (20.0, "p4")


def test_no_lead_time_offers_every_decision() -> None:
    ed = pl.DataFrame({"e": ["nuke"], "d": ["p3"]})
    offered, late = offered_invest_set(ed, _commission(_source(lead=None, method=None), ["p3"]))
    assert offered.equals(ed)
    assert late is None
