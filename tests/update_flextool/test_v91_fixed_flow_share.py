"""Data version 91: ``fixed_flow_share`` of the outputs and inputs of units is new, a constant without a default; and through a workbook and back."""
from __future__ import annotations

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from tests.db_utils import new_db, round_trip, stored_values
from tests.update_flextool._rerun import at_version, copy_db, diff, migrate, restamp_file, snapshot, url_of

CLASSES = ("unit__outputNode", "unit__inputNode")


def test_the_upgrade_and_a_second_run(tmp_path_factory, tmp_path) -> None:
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "db.sqlite")
    migrate_database(url_of(path), backup=False)
    with open_database_mapping(url_of(path)) as db:
        for cls in CLASSES:
            new = db.get_item("parameter_definition", entity_class_name=cls, name="fixed_flow_share")
            assert (new["parsed_value"], new["parameter_type_list"], new["parameter_group_name"]) == (None, ("float",), "basics")
            assert db.find_parameter_values(entity_class_name=cls, parameter_definition_name="fixed_flow_share") == []
    before = snapshot(path)
    restamp_file(path, 90)
    migrate(path)
    assert diff(before, snapshot(path)) == []


def test_the_shares_survive_a_workbook(tmp_path) -> None:
    given = {("unit__outputNode", ("U", "A")): 0.6, ("unit__outputNode", ("U", "B")): 0.4, ("unit__inputNode", ("U", "C")): 1.0}
    entities = [("unit", ("U",)), *(("node", (n,)) for n in "ABC"), *given]
    url = round_trip(new_db(tmp_path / "src.sqlite", entities=entities,
                            parameter_values=[(*arc, "fixed_flow_share", share, "base") for arc, share in given.items()]), tmp_path)
    back = {key[:2]: value for key, value in stored_values(url).items() if key[2] == "fixed_flow_share"}
    assert back == given
