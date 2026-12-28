"""Construction lead time behaviour-change notice: an upgraded database (carrying the marker) prints one notice per run
naming the entities with a lead time, and no others, also over a chain of solves; without the marker nothing is printed."""
from __future__ import annotations

import pytest

from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import PLANT, b64, make_db
from tests.engine.test_construction_lead_time_limits import ENTITIES, _values
from tests.engine.test_user_constraint_capacity_terms import CHAIN, SINGLE

pytestmark = pytest.mark.solver

MARKER = "flextool_behaviour_change:construction_lead_time_commissioning"
NOTICE = "With a construction lead time, 'invested' and the per-period investment limits count capacity coming online"


def _notices(tmp_path_factory, log, alt: str, chain: list, marker: bool) -> list[str]:
    """The notices of a run in which coal_plant invests with a lead time of 5 years and wind_plant, with one of 0, without."""
    from flextool.engine import run_chain_from_db

    values = _values(5.0, {"p2025": 100.0, "p2030": 50.0}) + [
        ["unit", "wind_plant", k, b64(v)] for k, v in (("invest_method", "invest_total"), ("invest_max_total", 100.0), ("invest_cost", 900.0),
                                                       ("discount_rate", 0.05), ("lifetime_technical", 30.0), ("construction_lead_time", 0.0))]
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=ENTITIES)
    if marker:
        with open_database_mapping(url) as db:
            db.add_item("metadata", name=MARKER, value="77")
            db.commit_session("behaviour-change marker")
    log()
    run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_w"))
    return [line for line in log.notices() if NOTICE in line]


def test_notice_printed_once_per_run(tmp_path_factory, coded_log) -> None:
    (line,) = _notices(tmp_path_factory, coded_log, "lt_notice", CHAIN, marker=True)
    assert f"Affected entities: {PLANT}." in line and MARKER in line


def test_no_notice_without_the_marker(tmp_path_factory, coded_log) -> None:
    assert _notices(tmp_path_factory, coded_log, "lt_no_marker", SINGLE, marker=False) == []
