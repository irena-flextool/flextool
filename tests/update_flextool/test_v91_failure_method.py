"""Data version 91: ``large_failure_method`` is new, with the requirement of earlier versions as its default.  The upgrade changes no value of a
plant of several units with a ``large_failure_ratio`` and has nothing to say about it."""
from __future__ import annotations

import contextlib
import io

from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from tests.update_flextool._rerun import at_version, copy_db, url_of, version_of

LINK, RATIO = "reserve__upDown__unit__node", "large_failure_ratio"
VALUES = {("unit", ("gas",), "virtual_unitsize"): 100.0, ("unit", ("gas",), "existing"): 3.0, (LINK, ("rs", "up", "gas", "n"), RATIO): 1.0,
          ("reserve__upDown__group", ("rs", "up", "g"), "reserve_method"): "large_failure_only"}


def test_the_upgrade_keeps_the_requirement(tmp_path_factory, tmp_path) -> None:
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "db.sqlite")
    with open_database_mapping(url_of(path)) as db:
        for cls, name in (("alternative", "Base"), ("upDown", "up"), ("reserve", "rs"), ("group", "g"), ("node", "n"), ("unit", "gas")):
            if cls == "alternative":
                if not db.get_item("alternative", name=name):
                    db.add_alternative(name=name)
            elif not db.get_item("entity", entity_class_name=cls, entity_byname=(name,)):
                db.add_entity(entity_class_name=cls, entity_byname=(name,))
        for cls, byname in {(cls, byname) for cls, byname, _name in VALUES if len(byname) > 1}:
            db.add_entity(entity_class_name=cls, entity_byname=byname)
        for (cls, byname, name), v in VALUES.items():
            raw, kind = to_database(v)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name, alternative_name="Base", value=raw, type=kind)
        db.commit_session("v90 test data")
    assert version_of(path) == 90
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    assert version_of(path) == 91 and "gas" not in out.getvalue()
    with open_database_mapping(url_of(path)) as db:
        kept = {(pv["entity_class_name"], pv["entity_byname"], pv["parameter_definition_name"]): pv["parsed_value"] for pv in db.find_parameter_values()
                if pv["entity_byname"][-1] in ("gas", "n", "g")}
        assert kept == VALUES
        for cls in ("unit", "storage", "connection"):
            assert db.get_item("parameter_definition", entity_class_name=cls, name="large_failure_method")["parsed_value"] == "whole_flow"
        text = db.get_item("parameter_definition", entity_class_name=LINK, name=RATIO)["description"]
    assert "`large_failure_method` of the unit" in text
