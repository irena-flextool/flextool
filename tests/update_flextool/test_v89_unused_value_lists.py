"""Data version 89: the value lists that no definition of the schema uses are removed.

The bundled v25 template migrated to 88 has the lists ``has_DC`` (yes), ``has_invest`` (yes), ``optional_output``
(yes, no) and ``results`` (summary_only, limited_period, limited_period_time, full_period, full_period_time), and no
definition on any of them.  One copy gets a definition of the user's on ``optional_output`` (``model.my_flag``).
After step 89:

* the plain copy has none of the four lists;
* the other copy keeps ``optional_output`` with its members (``my_flag`` is on it) and loses the other three;
* a second run of the step changes nothing.
"""
from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import pytest

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.v89 import V89_UNUSED_LISTS, _migrate_v89_schema_batch
from flextool.update_flextool.db_migration.v90_names import V90_CO2_CHOICES

_FOUR = {"has_DC": ["yes"], "has_invest": ["yes"], "optional_output": ["yes", "no"],
         "results": ["summary_only", "limited_period", "limited_period_time", "full_period", "full_period_time"]}


@pytest.fixture(scope="module")
def v88_path(tmp_path_factory) -> Path:
    from flextool._resources import package_data_path
    from flextool.update_flextool.initialize_database import initialize_database

    path = tmp_path_factory.mktemp("v89_lists") / "v88.sqlite"
    with contextlib.redirect_stdout(io.StringIO()):
        initialize_database(str(package_data_path("schemas/pre_v26/flextool_template_v25.json")), str(path))
        migrate_database(f"sqlite:///{path.as_posix()}", up_to=88)
    return path


def _lists(url: str) -> dict[str, list]:
    with open_database_mapping(url) as db:
        members: dict[str, list] = {}
        for item in db.get_items("list_value"):
            members.setdefault(item["parameter_value_list_name"], []).append((item["index"], item["parsed_value"]))
        return {name: [v for _i, v in sorted(vals)] for name, vals in members.items()}


def _copy(v88_path: Path, folder: Path) -> str:
    dst = folder / "db.sqlite"
    shutil.copy(v88_path, dst)
    return f"sqlite:///{dst.as_posix()}"


def test_the_seed_has_the_four_lists_and_no_definition_on_them(v88_path: Path) -> None:
    url = f"sqlite:///{v88_path.as_posix()}"
    assert set(V89_UNUSED_LISTS) == set(_FOUR)
    assert {name: _lists(url)[name] for name in _FOUR} == _FOUR
    with open_database_mapping(url) as db:
        assert not {pd["parameter_value_list_name"] for pd in db.get_items("parameter_definition")} & set(_FOUR)


def test_unused_lists_are_removed(v88_path: Path, tmp_path: Path) -> None:
    url = _copy(v88_path, tmp_path)
    before = _lists(url)
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    after = _lists(url)
    assert not set(_FOUR) & set(after)
    renamed = {"co2_methods": [V90_CO2_CHOICES.get(member, member) for member in before["co2_methods"]]}  # by step 90
    assert after == {name: members for name, members in {**before, **renamed}.items() if name not in _FOUR}


def test_a_list_with_a_definition_of_the_user_stays(v88_path: Path, tmp_path: Path) -> None:
    url = _copy(v88_path, tmp_path)
    with open_database_mapping(url) as db:
        db.add_item("parameter_definition", entity_class_name="model", name="my_flag",
                    parameter_value_list_name="optional_output")
        db.commit_session("a definition of the user on optional_output")
    with contextlib.redirect_stdout(io.StringIO()):
        migrate_database(url)
    after = _lists(url)
    assert after["optional_output"] == ["yes", "no"]
    assert not {"has_DC", "has_invest", "results"} & set(after)
    with open_database_mapping(url) as db:
        _migrate_v89_schema_batch(db)  # a second run
    assert _lists(url) == after
