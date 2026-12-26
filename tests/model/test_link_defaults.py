"""A reserve link without a ``max_share`` offers its whole capacity (default 1), and a profile link without a
``profile_method`` limits (default *upper_limit*), also beside a link of the class that has a value.

Reserves (``tests/model/test_round_trip_storage.py``'s ``_base`` on ``tests/fixtures/tests.json`` alternative ``init``):
balance node ``elec`` with demand 50 MW in one 1-h step, unit ``cheap`` (1000 MW, 10 CUR/MWh); upward reserve ``rs`` of
group ``g`` {elec}, ``timeseries_only``, penalty 5000 CUR/MW, so every MW that can be held is held.

A: reservation 30, only the link of ``cheap``, no value: cheap has 950 MW free, holds 30.
B: reservation 1010, and unit ``peak`` (200 MW, 100 CUR/MWh) with ``max_share`` 0.01: peak meets the demand (90 CUR/MWh
   more than cheap, far below the penalty), so cheap holds its whole 1000 MW; peak holds 0.01 * 200 = 2; shortfall
   1010 - 1002 = 8.
Zero: A with ``max_share`` 0: holds 0, shortfall 30.
Storage: S (1 h of 22.5 MW, 50 of 100 MWh) with the only link, no value, reservation 10: holds 10.

Profiles: the LP of a link on the default is the LP of a link with *upper_limit*.

Upgraded from data version 89, where these links did nothing: A holds 0 (shortfall 30), and the profile link leaves the
LP of the model without the link.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import scenario_chain
from tests.engine._lp_rows import assert_same_lp
from tests.engine._unit_db import RunCache, b64, make_db, run
from tests.model.test_round_trip_storage import R1_BASE, R1_SIZES, _base, _round_trip, _twin
from tests.model.test_stochastic_time_params import SINGLE, STOCHASTICS_JSON
from tests.model.test_storage_flow_links import _profile
from tests.model.test_storage_reserves import STORAGE, _group, _join, _provider, _reserve, _shortfall
from tests.update_flextool._rerun import migrate, restamp

pytestmark = pytest.mark.solver

_RUNS = RunCache()
UNIT = "reserve__upDown__unit__node"


def _solve(tmp_path_factory, name: str, *parts):
    entities, values = _join(*parts)
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=name, values=values, base_chain=["init"], entities=entities)
    return list(steps.values())[-1]


@pytest.mark.parametrize(("reservation", "own", "peak", "held", "shortfall"), [
    (30.0, {}, None, {"cheap": 30.0}, 0.0),
    (1010.0, {}, 0.01, {"cheap": 1000.0, "peak": 2.0}, 8.0),
    (30.0, {"max_share": 0.0}, None, {"cheap": 0.0}, 30.0),
], ids=["alone", "beside_a_link_with_a_value", "zero"])
def test_a_unit_link(tmp_path_factory, reservation, own, peak, held, shortfall) -> None:
    others = [] if peak is None else [_provider(UNIT, "peak", max_share=peak)]
    step = _solve(tmp_path_factory, "unit_link", _base(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=bool(others)),
                  _group(reservation=reservation), _provider(UNIT, "cheap", **own), *others)
    assert {unit: _reserve(step, unit) for unit in held} == pytest.approx(held, abs=1e-6)
    assert _shortfall(step) == pytest.approx(shortfall, abs=1e-6)


def test_a_storage_link(tmp_path_factory) -> None:
    step = _solve(tmp_path_factory, "storage_link", _base(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=False),
                  _round_trip(number_of_existing_storages=1.0, **R1_SIZES, storage_state_start=0.5),
                  _group(reservation=10.0), _provider(STORAGE, "S"))
    assert _reserve(step, "S|flow") == pytest.approx(10.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(0.0, abs=1e-6)


def _on_the_default(link: tuple[list, list]) -> tuple[list, list]:
    return link[0], [row for row in link[1] if row[2] != "profile_method"]


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside_a_link_with_a_value"])
@pytest.mark.parametrize("target", ["connection", "state", "discharge"])
def test_a_profile_link(tmp_path_factory, target, beside) -> None:
    if target == "connection":
        device = _twin(energy=100.0, flow=22.5, storage_state_start=0.0)
        cls, owner, targets = "connection__profile", "link", (None, None)
    else:
        device = _round_trip(number_of_existing_storages=1.0, **R1_SIZES)
        cls, owner, targets = "storage__profile", "S", (target, "charge" if target == "discharge" else "state")
    link = _profile(cls, [owner, "f"], [0.1, 0.05], "upper_limit", targets[0])
    other = [_profile(cls, [owner, "h"], [0.9, 0.9], "upper_limit", targets[1], name="h")] if beside else []
    own, default, unlinked = (_solve(tmp_path_factory, "profile_link", _base(**R1_BASE), device, *other, *part)
                              for part in ([link], [_on_the_default(link)], []))
    assert_same_lp(own, default)
    assert default.solution.obj > unlinked.solution.obj * 1.001  # the profile binds


def test_a_connection_link_reads_the_forecasts(tmp_path_factory) -> None:
    """The ``wind`` profile (a value per forecast) with the connection ``cx`` as its only user in the
    ``include_stochastics`` group: on the default, ``cx`` counts as with *upper_limit* (the same LP)."""
    def only_the_connection(data: dict) -> None:
        for section in ("entities", "entity_alternatives"):
            data[section] = [r for r in data[section] if not (r[0] == "group__unit" and r[1][1] == "wind_plant")]

    entities = [["connection", "cx", None], ["connection__node__node", ["cx", "demand_node", "downriver"], None],
                ["connection__profile", ["cx", "wind"], None], ["group__connection", ["add_stochastics", "cx"], None]]
    values = [["connection", "cx", "existing", b64(10.0, "float")]]
    method = [["connection__profile", ["cx", "wind"], "profile_method", b64("upper_limit", "str")]]
    own, default = (list(run(tmp_path_factory, *make_db(
        tmp_path_factory, alt="cx", values=[*values, *extra], entities=entities, fixture_json=STOCHASTICS_JSON,
        base_chain=scenario_chain(STOCHASTICS_JSON, SINGLE), mutate=only_the_connection)).values())[-1]
        for extra in (method, []))
    assert_same_lp(own, default)


def _upgraded(tmp_path_factory, name: str, former: dict, *parts):
    """The model solved after the upgrade from data version 89, where the definitions *former* had those defaults."""
    entities, values = _join(*parts)
    url, scenario = make_db(tmp_path_factory, alt=name, values=values, base_chain=["init"], entities=entities)
    with open_database_mapping(url) as db:
        for (cls, parameter), default in former.items():
            raw, kind = to_database(default) if default is not None else (None, None)
            pdef = db.get_item("parameter_definition", entity_class_name=cls, name=parameter)
            db.update_parameter_definition(id=pdef["id"], default_value=raw, default_type=kind)
        restamp(db, 89)
        db.commit_session("a database of FlexTool 4.8.1")
    migrate(Path(url.removeprefix("sqlite:///")))
    return list(run(tmp_path_factory, url, scenario).values())[-1]


def test_an_upgraded_reserve_link_still_holds_nothing(tmp_path_factory) -> None:
    step = _upgraded(tmp_path_factory, "old_reserve", {(UNIT, "max_share"): None},
                     _base(steps=1, inflow=[-50.0], cheap_avail=[1.0], peak=False), _group(reservation=30.0),
                     _provider(UNIT, "cheap"))
    assert _reserve(step, "cheap") == pytest.approx(0.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(30.0, abs=1e-6)


def test_an_upgraded_profile_link_still_limits_nothing(tmp_path_factory) -> None:
    device = _twin(energy=100.0, flow=22.5, storage_state_start=0.0)
    link = _on_the_default(_profile("connection__profile", ["link", "f"], [0.1, 0.05], "none"))
    upgraded = _upgraded(tmp_path_factory, "profile_link", {("connection__profile", "profile_method"): "none"},
                         _base(**R1_BASE), device, link)
    assert_same_lp(upgraded, _solve(tmp_path_factory, "profile_link", _base(**R1_BASE), device))
