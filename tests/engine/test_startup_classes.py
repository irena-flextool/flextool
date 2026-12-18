"""The ``startup_method`` members read as the engine's startup classes (plan §2 "Engine").

``linear`` is the class ``linear`` (continuous units online), ``integer`` the class ``binary`` (whole units, a MIP);
``binary`` (the member before data version 83, only in a database that was never upgraded) reads as ``integer``.

The model is the ``test_online_connections`` "mixed" chain on ``tests.json`` (built from JSON under the pytest tmp
dir): ``coal_plant`` online by its ``minimum_time_method`` (class linear, no startup_method), the CHP unit
``coal_chp``, the regular connection ``west_east``, the one-way ``west_north`` and the one-variable ``east_north``.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import polars as pl
import pytest
from spinedb_api import to_database

from flextool.input_derivation._method_constants import startup_class
from flextool.input_derivation._process_method import derive_process_method
from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import b64, make_db, run, utf8
from flextool.update_flextool.db_handle import open_database_mapping

pytestmark = pytest.mark.solver

CHAIN = ["init", "west", "coal", "heat", "coal_chp", "coal_min_updowntime", "network"]
ENTITIES = [["connection", "en_exact", None], ["connection__node__node", ["en_exact", "east", "north"], None]]
SHAPES = [["connection", "en_exact", "transfer_method", b64("exclusive_mip", "str")],
          ["connection", "en_exact", "existing", b64(50.0, "float")],
          ["connection", "west_north", "transfer_method", b64("unidirectional", "str")],
          ["connection", "east_north", "transfer_method", b64("no_losses_no_variable_cost", "str")]]
#: process -> its startup_method.
MEMBERS = {"coal_chp": "integer", "west_east": "linear", "west_north": "integer", "east_north": "linear"}
LINEAR = {"coal_plant", "west_east", "east_north"}
INTEGER = {"coal_chp", "west_north"}


def test_startup_class_of_each_member() -> None:
    """Plan §2: the class of each member; ``binary`` (before data version 83) reads as ``integer``; an unknown value
    is its own class."""
    assert {raw: startup_class(raw) for raw in ("no_startup", "linear", "integer", "binary", "other")} == {
        "no_startup": "no_startup", "linear": "linear", "integer": "binary", "binary": "binary", "other": "other"}


def _values() -> list:
    out = list(SHAPES)
    for p, method in MEMBERS.items():
        cls = "unit" if p == "coal_chp" else "connection"
        out += [[cls, p, "startup_method", b64(method, "str")], [cls, p, "startup_cost", b64(3.0, "float")]]
    return out


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    url, scen = make_db(tmp_path_factory, alt="sc_members", values=_values(), base_chain=CHAIN, entities=ENTITIES)
    return list(run(tmp_path_factory, url, scen).values())[-1]


def _p(frame) -> set[str]:
    return set() if frame is None else set(utf8(frame.select(frame.columns[0]))[frame.columns[0]].to_list())


def test_members_give_their_online_sets_and_classes(step) -> None:
    fd, prov = step.flex_data, step.flex_data_provider
    assert _p(fd.process_online_linear) == LINEAR
    assert _p(fd.process_online_integer) == INTEGER
    assert _p(fd.process_online) == LINEAR | INTEGER
    assert _p(prov.get("solve_data/process_online_integer")) == INTEGER  # the _calc_params MIP set
    assert _p(prov.get("solve_data/process_online_linear")) == LINEAR
    sm = dict(utf8(prov.get("input/process__startup_method")).select("process", "startup_method").iter_rows())
    assert {p: sm[p] for p in MEMBERS} == {"coal_chp": "binary", "west_east": "linear", "west_north": "binary",
                                           "east_north": "linear"}


def test_w0228_names_the_stored_member(tmp_path: Path, schema_db_url: str) -> None:
    """A regular connection with two arcs (fork_yes) and startup_method integer has no method (W-0228); the note
    names the stored member, not its class."""
    path = tmp_path / "w0228.sqlite"
    shutil.copy(schema_db_url.removeprefix("sqlite:///"), path)
    with open_database_mapping(f"sqlite:///{path}") as db:
        for cls, byname in [("node", ("a",)), ("node", ("b",)), ("node", ("c",)), ("connection", ("x",)),
                            ("connection__node__node", ("x", "a", "b")),
                            ("connection__node__node", ("x", "a", "c"))]:
            db.add_entity(entity_class_name=cls, entity_byname=byname)
        val, typ = to_database("integer")
        db.add_parameter_value(entity_class_name="connection", entity_byname=("x",),
                               parameter_definition_name="startup_method", alternative_name="base", value=val,
                               type=typ)
        db.commit_session("w0228")

    class _Provider:
        def __init__(self) -> None:
            self.frames = {"input/process__startup_method": pl.DataFrame(
                {"process": ["x"], "startup_method": ["binary"]})}

        def has(self, key: str) -> bool:
            return key in self.frames

        def get(self, key: str) -> pl.DataFrame:
            return self.frames[key]

        def put(self, key: str, frame: pl.DataFrame) -> None:
            self.frames[key] = frame

    with capture_coded() as got, open_database_mapping(f"sqlite:///{path}") as db:
        derive_process_method(db, _Provider(), logging.getLogger(__name__), ct_method_overrides={})
    assert [(c.code, n, c.details.get(n)) for c in got.calls for n in c.names if c.code == "W-0228"] == [
        ("W-0228", "x", "ct_method regular, startup_method integer, fork_method fork_yes")]
