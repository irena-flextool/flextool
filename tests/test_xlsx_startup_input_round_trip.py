"""Workbook round-trip of the start-up input (``unit__inputNode.startup_input_method`` / ``startup_energy``,
database version 79).

The two parameters exist only on ``unit__inputNode``, while the workbook merges unit__inputNode and unit__outputNode
into the ``unit_node`` sheets.  A database built from the live master template (never a checked-in .sqlite) with a
``startup_only`` arc (period-map ``startup_energy``) and a ``startup_and_input`` arc (constant) is exported to xlsx
and imported into a fresh template: the values and the arcs come back.  The Excel and database readers see the arc
as an ordinary entity (only the engine hides a ``startup_only`` arc).
"""
from __future__ import annotations

import pytest
from spinedb_api import Map

from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db, plain, round_trip, stored_values


ENTITIES = [("unit", ("cp",)), ("node", ("coal_n",)), ("node", ("oil_n",)), ("node", ("elec",)),
            ("unit__inputNode", ("cp", "coal_n")), ("unit__inputNode", ("cp", "oil_n")),
            ("unit__outputNode", ("cp", "elec"))]
VALUES = [
    ("unit__inputNode", ("cp", "oil_n"), "startup_input_method", "startup_only"),
    ("unit__inputNode", ("cp", "oil_n"), "startup_energy",
     Map(indexes=["p2030", "p2040"], values=[2.0, 1.5], index_name="period")),
    ("unit__inputNode", ("cp", "coal_n"), "startup_input_method", "startup_and_input"),
    ("unit__inputNode", ("cp", "coal_n"), "startup_energy", 0.5),
]


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, set]:
    folder = tmp_path_factory.mktemp("startup_rt")
    url = round_trip(new_db(folder / "src.sqlite", entities=ENTITIES,
                            parameter_values=[(*row, "base") for row in VALUES]), folder)
    with open_database_mapping(url) as db:
        entities = {(e["entity_class_name"], tuple(e["entity_byname"])) for e in db.get_items("entity")}
    return stored_values(url), entities


@pytest.mark.parametrize("cls,byname,name,value", VALUES, ids=[f"{v[2]}.{v[1][1]}" for v in VALUES])
def test_start_up_values_survive_the_workbook(round_tripped, cls, byname, name, value) -> None:
    values, _ = round_tripped
    key = (cls, byname, name, "base")
    assert key in values, f"{name} of {byname} was lost on the workbook round-trip"
    assert plain(values[key]) == plain(value)


def test_start_up_arcs_survive_the_workbook(round_tripped) -> None:
    """Both input arcs (the startup_only one too) and the output arc come back as entities of their own class."""
    _, entities = round_tripped
    assert {("unit__inputNode", ("cp", "coal_n")), ("unit__inputNode", ("cp", "oil_n")),
            ("unit__outputNode", ("cp", "elec"))} <= entities
