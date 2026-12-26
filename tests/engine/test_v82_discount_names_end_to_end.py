"""``social_discount_rate``, ``discount_offset_investment`` and ``discount_offset_operations`` keep their values when
an older database is upgraded (data version 82).

``tests.json`` with an override alternative that sets the three away from their defaults: rate 0.03, offsets 1 and
0.25.  The same database written with the version-81 names (``inflation_rate``, ``inflation_offset_investment``,
``inflation_offset_operations``) and stamped 81, migrated, is the database written with the new names (so every
scenario builds the same LP).  What the three do in a model: ``test_annuity_timing.py``.
"""
from __future__ import annotations

import json

from flextool.update_flextool.db_migration.v82 import V82_PARAMETER_RENAMES
from tests.engine._unit_db import FLEXTOOL_ROOT, add_override_alternative, b64
from tests.engine.test_v81_names_end_to_end import database_content

TESTS_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "tests.json"
SETTINGS = {"social_discount_rate": 0.03, "discount_offset_investment": 1.0, "discount_offset_operations": 0.25}
NEW_TO_OLD = {new: old for old, new in V82_PARAMETER_RENAMES.items()}


def _as_version_81(data: dict) -> dict:
    """``data`` written with the version-81 names (definitions, types and values) and stamped 81."""
    old = json.loads(json.dumps(data))
    old["parameter_definitions"] = [[r[0], NEW_TO_OLD.get(r[1], r[1]) if r[0] == "model" else r[1], *r[2:]]
                                    for r in old["parameter_definitions"]]
    for r in old["parameter_definitions"]:
        if r[:2] == ["model", "version"]:
            r[2] = b64(81, "float")
    old["parameter_types"] = [[r[0], NEW_TO_OLD.get(r[1], r[1]) if r[0] == "model" else r[1], *r[2:]]
                              for r in old["parameter_types"]]
    old["parameter_values"] = [[r[0], r[1], NEW_TO_OLD.get(r[2], r[2]) if r[0] == "model" else r[2], *r[3:]]
                               for r in old["parameter_values"]]
    return old


def test_version_81_names_migrate_to_the_same_database(tmp_path) -> None:
    """The settings written under the version-81 names, migrated: the same definitions, list members, entities and
    values (each stored value under its new name) as the database written with the new names."""
    from flextool.update_flextool.db_migration import migrate_database
    from tests.db_utils import json_to_db

    data = json.loads(TESTS_JSON.read_text(encoding="utf-8"))
    add_override_alternative(data, "discount_settings", [["model", "flexTool", name, b64(v, "float")]
                                                         for name, v in SETTINGS.items()], ["init"])
    old = _as_version_81(data)
    assert {r[2] for r in old["parameter_values"] if r[0] == "model"} >= set(V82_PARAMETER_RENAMES)
    content = {}
    for name, version in (("old", old), ("new", data)):
        (tmp_path / f"{name}.json").write_text(json.dumps(version), encoding="utf-8")
        url = json_to_db(tmp_path / f"{name}.json", tmp_path / f"{name}.sqlite")
        migrate_database(url)
        content[name] = database_content(url)
    assert not {k for k in content["old"]["defs"] if k[0] == "model" and k[1] in V82_PARAMETER_RENAMES}
    for part in content["new"]:
        assert content["old"][part] == content["new"][part], part
