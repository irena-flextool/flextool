"""The storage view (``flextool/engine/input/_storage_view.py``): how the engine reads the ``storage`` class.

Expected values come from ``specs/release_4.8.0/st1a/spec.md``: a ``node_is_the_storage`` storage S on node X gives X
``node_type`` storage and S's parameters under their node names; ``storage__profile(S, p)`` is ``node__profile(X,
p)``; ``group__storage(g, S)`` counts X in g's investment limits (``group_entity``) once, also when
``group__node(g, X)`` is there, and adds nothing to ``group__node``.  The LP identity of the migrated fixtures is
``tools/lp_snapshot.py``'s proof; these tests pin the guards and the group membership.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._storage_view import build_storage_view
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db

REPO = Path(__file__).resolve().parents[2]


def _view(**kw):
    args = {"storages": ["s"], "links": [("s", "x")], "methods": {"s": "node_is_the_storage"},
            "node_types": {"x": "balance"}, "unit_sizes": {"s": 10.0}, "warn": False}
    args.update(kw)
    return build_storage_view(**args)


def test_a_storage_maps_to_its_node() -> None:
    assert dict(_view().node_of) == {"s": "x"}


@pytest.mark.parametrize("kw, text", [
    ({"links": [("s", "x"), ("s", "y")], "node_types": {"x": "balance", "y": "balance"}},
     "storage s is linked to more than one node by storage__node (x, y)"),
    ({"node_types": {"x": "commodity"}}, "storage s is linked to node x, whose node_type is commodity"),
    ({"node_types": {"x": "balance_within_period"}},
     "storage s is linked to node x, whose node_type is balance_within_period"),
    ({"unit_sizes": {}}, "storage s has no unit_size_energy above 0"),
    ({"unit_sizes": {"s": 0.0}}, "storage s has no unit_size_energy above 0"),
    ({"storages": ["s", "t"], "links": [("s", "x"), ("t", "x")], "methods": {},
      "unit_sizes": {"s": 1.0, "t": 1.0}}, "node x has more than one node_is_the_storage storage (s, t)"),
])
def test_guards(kw, text) -> None:
    with pytest.raises(FlexToolConfigError) as err:
        _view(**kw)
    assert text in str(err.value)


def test_the_default_failure_method_written_out_is_no_error() -> None:
    """*whole_flow* asks for nothing, as no value does; another method belongs to the built-in storages."""
    assert dict(_view(values={"large_failure_method": {"s": "whole_flow"}}).node_of) == {"s": "x"}
    with pytest.raises(FlexToolConfigError, match="storage s is node_is_the_storage, which takes no large_failure_method"):
        _view(values={"large_failure_method": {"s": "equal_subunit_share"}})


def test_a_storage_without_a_node_is_left_out_with_a_warning() -> None:
    from tests._support.coded_warnings import capture_coded

    with capture_coded() as got:
        view = _view(links=[], warn=True)
    assert dict(view.node_of) == {}
    assert got.names("W-0313") == ["s"]


@pytest.fixture(scope="module")
def reader_with_groups(tmp_path_factory):
    """tests.json (data version 85) with groups ``gs`` (group__storage(gs, battery) only) and ``gb`` (both
    group__storage(gb, battery) and group__node(gb, battery)); scenario ``5weeks_battery_intraperiod_blocks``
    (battery is a storage there)."""

    from flextool.engine.input._spinedb_reader import SpineDbReader

    work = tmp_path_factory.mktemp("storage_view")
    data = json.loads((REPO / "tests" / "fixtures" / "tests.json").read_text(encoding="utf-8"))
    (work / "f.json").write_text(json.dumps(data), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        url = new_db(work / "f.sqlite", work / "f.json")
    with open_database_mapping(url) as db:
        for g in ("gs", "gb"):
            db.add_item("entity", entity_class_name="group", name=g)
            db.add_item("entity", entity_class_name="group__storage", entity_byname=(g, "battery"))
        db.add_item("entity", entity_class_name="group__node", entity_byname=("gb", "battery"))
        db.commit_session("groups")
    return SpineDbReader(url, scenario="5weeks_battery_intraperiod_blocks")


def _pairs(frame, a: str, b: str) -> set[tuple[str, str]]:
    return {(str(x), str(y)) for x, y in frame.select(a, b).iter_rows()}


def test_group_storage_counts_the_node_once_in_investment_groups(reader_with_groups) -> None:
    from flextool.engine.preprocess.params._projection import group_entity, group_node

    members = group_entity(reader_with_groups)
    pairs = [(str(g), str(e)) for g, e in members.select("g", "e").iter_rows()]
    assert pairs.count(("gs", "battery")) == 1
    assert pairs.count(("gb", "battery")) == 1
    # group__node is unchanged: gs reaches only the investment limits.
    assert ("gs", "battery") not in _pairs(group_node(reader_with_groups), "g", "n")
    assert ("gb", "battery") in _pairs(group_node(reader_with_groups), "g", "n")


def test_storage_reads_as_its_node(reader_with_groups) -> None:
    """battery (tests.json alternatives battery + bind_battery_intraperiod_blocks): node_type storage, unit size 50
    and one existing unit (the v84 existing 50 MWh), the alternative's bind_intraperiod_blocks."""
    r = reader_with_groups
    types = {str(n): str(v) for n, v in r.parameter("node", "node_type").select("name", "value").iter_rows()}
    assert types["battery"] == "storage"
    assert {str(n): v for n, v in r.parameter("node", "virtual_unitsize").select("name", "value").iter_rows()} \
        == {"battery": 50.0}
    assert {str(n): v for n, v in r.parameter("node", "existing").select("name", "value").iter_rows()} \
        == {"battery": 1.0}
    binding = {str(n): str(v) for n, v in
               r.parameter("node", "storage_binding_method").select("name", "value").iter_rows()}
    assert binding["battery"] == "bind_intraperiod_blocks"


def test_input_derivation_route_sees_the_same_view(reader_with_groups) -> None:
    """The proxy of the input derivation gives the same node vocabulary as the reader."""
    import spinedb_api as api

    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    with open_database_mapping(reader_with_groups.db_url) as db:
        db.fetch_all("entity")
        db.fetch_all("parameter_value")
        api.filters.scenario_filter.scenario_filter_from_dict(
            db, api.filters.scenario_filter.scenario_filter_config("5weeks_battery_intraperiod_blocks"))
        view = StorageViewMapping(db)
        members = {tuple(e["entity_byname"]) for e in view.find_entities(entity_class_name="group__storage_node")}
        types = {pv["entity_byname"][0]: pv["parsed_value"]
                 for pv in view.find_parameter_values(entity_class_name="node", parameter_definition_name="node_type")}
        sizes = {pv["entity_byname"][0]: pv["parsed_value"] for pv in view.find_parameter_values(
            entity_class_name="node", parameter_definition_name="virtual_unitsize")}
    assert members == {("gs", "battery"), ("gb", "battery")}
    assert types["battery"] == "storage"
    assert sizes == {"battery": 50.0}
    assert dict(view.storage_view.node_of) == dict(reader_with_groups.storage_view.node_of)


class _CountingMapping:
    """A mapping proxy that records the keyword arguments of each ``find_parameter_values`` call."""

    def __init__(self, db) -> None:
        self._db = db
        self.value_reads: list[dict] = []

    def __getattr__(self, name: str):
        return getattr(self._db, name)

    def find_parameter_values(self, **kwargs) -> list:
        self.value_reads.append(kwargs)
        return self._db.find_parameter_values(**kwargs)


@pytest.mark.parametrize("scenario, reads, storages", [
    # base: no storage is active (tests.json activates each storage in its own alternative).
    ("base", [], {}),
    # battery is a node_is_the_storage storage on node battery: one read of every value, not one per parameter.
    ("5weeks_battery_intraperiod_blocks", [{}], {"battery": "battery"}),
])
def test_the_view_reads_the_values_once_and_not_without_storages(reader_with_groups, scenario, reads,
                                                                 storages) -> None:
    """The input-derivation route builds the view from one read of the scenario's values (a filtered read queries
    the database again for each parameter); a scenario without a storage needs no value to project the storage
    definitions under their node names."""
    import spinedb_api as api

    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

    with open_database_mapping(reader_with_groups.db_url) as db:
        api.filters.scenario_filter.scenario_filter_from_dict(
            db, api.filters.scenario_filter.scenario_filter_config(scenario))
        counting = _CountingMapping(db)
        view = StorageViewMapping(counting)
        assert counting.value_reads == reads
        assert dict(view.storage_view.node_of) == storages
        # The storage definitions are on the node either way (the backend reads their defaults).
        assert view.find_parameter_definitions(entity_class_name="node", name="virtual_unitsize")


def test_mixed_units_warning_counts_group_storage_members(reader_with_groups, tmp_path) -> None:
    """W-0107 (a group capacity limit over members in different units): group g2 with cumulative_max_capacity over
    the storage battery (``group__storage``; its node in t) and the unit wind_plant (output west, MWh) warns, as a
    ``group__node`` membership of battery does."""
    import logging
    import shutil

    import spinedb_api as api

    from flextool.input_derivation._validators import validate_units_of_measure
    from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping
    from tests._support.coded_warnings import capture_coded

    src = Path(reader_with_groups.db_url.removeprefix("sqlite:///"))
    dst = tmp_path / "g2.sqlite"
    shutil.copy(src, dst)
    url = f"sqlite:///{dst.as_posix()}"
    with open_database_mapping(url) as db:
        db.add_item("entity", entity_class_name="group", name="g2")
        db.add_item("entity", entity_class_name="group__storage", entity_byname=("g2", "battery"))
        db.add_item("entity", entity_class_name="group__unit", entity_byname=("g2", "wind_plant"))
        for cls, ent, name, value in (("group", "g2", "cumulative_max_capacity", 100.0),
                                      ("node", "battery", "unit_of_measure", "t")):
            raw, typ = api.to_database(value)
            db.add_item("parameter_value", entity_class_name=cls, entity_byname=(ent,),
                        parameter_definition_name=name, alternative_name="init", value=raw, type=typ)
        db.commit_session("g2")
    with open_database_mapping(url) as db:
        db.fetch_all("entity")
        db.fetch_all("parameter_value")
        api.filters.scenario_filter.scenario_filter_from_dict(
            db, api.filters.scenario_filter.scenario_filter_config("5weeks_battery_intraperiod_blocks"))
        with capture_coded() as got:
            validate_units_of_measure(StorageViewMapping(db), logging.getLogger("test"))
    assert "g2" in got.names("W-0107")


@pytest.mark.parametrize("name, path", [("unit_size_energy", ("period",)), ("number_of_existing_storages", ("time",))])
def test_a_storage_value_of_the_wrong_shape_is_an_input_error(name, path) -> None:
    """unit_size_energy takes a constant, number_of_existing_storages a constant or a period map (spec, schema):
    a period map of the unit size or a time map of the count is named with the shapes it may take."""
    with pytest.raises(FlexToolConfigError) as err:
        _view(label_paths={name: {"s": path}})
    text = str(err.value)
    assert f"storage 's', parameter {name!r}" in text
    assert "no unit_size_energy above 0" not in text
