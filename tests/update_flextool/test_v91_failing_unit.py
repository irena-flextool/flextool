"""Data version 91: a ``large_failure_ratio`` covers the failure of one unit; the upgrade names the plants whose reserve requirement
gets smaller, and changes no value.

Named: a unit and a connection with a ratio, a ``virtual_unitsize`` and several units, whatever the start-ups, a storage of two units, and a
plant of one unit or a storage with one or without a number that can invest.  Not named: a unit without ``virtual_unitsize``, one with it but a ratio of
0, a plant of one unit and a single storage (nothing changes for them), and a plant of a reserve or a direction without a large-failure
group.  Nothing is printed when no reserve group has a large-failure method."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
from spinedb_api import to_database

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import migrate_database
from tests.update_flextool._rerun import at_version, copy_db, url_of, version_of

RATIO = "large_failure_ratio"
#: ``{unit: (ratio, virtual_unitsize, existing, {alternative: {parameter: value}})}``; "other": the reserve of its ratio.
UNITS = {"gas": (1.0, 100.0, 3.0, {}), "mixed": (0.5, 100.0, 3.0, {"Fast": {"startup_method": "integer"}}), "one": (1.0, None, 3.0, {}),
         "zero": (0.0, 100.0, 3.0, {}), "nuclear": (1.0, 1000.0, 2.0, {"Base": {"startup_method": "integer"}}), "alone": (1.0, 100.0, 1.0, {}),
         "grows": (1.0, 100.0, 1.0, {"Fast": {"invest_method": "invest_total"}}), "retires": (1.0, 100.0, 1.0, {"Base": {"invest_method": "retire_total"}}),
         "elsewhere": (1.0, 100.0, 3.0, {}), "downward": (1.0, 100.0, 3.0, {})}
#: The (reserve, direction) of the ratio of a unit, rs up by default; neither of these has a large-failure group.
LINKS = {"elsewhere": ("other", "up"), "downward": ("rs", "down")}


def _database(tmp_path_factory, path: Path, method: str) -> Path:
    copy_db(at_version(tmp_path_factory, 90), path)
    with open_database_mapping(url_of(path)) as db:
        def entity(cls: str, *names: str) -> None:
            db.add_entity(entity_class_name=cls, entity_byname=names)

        def value(cls: str, byname: tuple, name: str, v, alternative: str = "Base") -> None:
            raw, kind = to_database(v)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=name,
                                   alternative_name=alternative, value=raw, type=kind)

        for name in ("Base", "Fast"):
            if not db.get_item("alternative", name=name):
                db.add_alternative(name=name)
        for direction in ("up", "down"):
            if not db.get_item("entity", entity_class_name="upDown", entity_byname=(direction,)):
                entity("upDown", direction)
        for cls, name in (("reserve", "rs"), ("reserve", "other"), ("group", "g"), ("node", "n"), ("node", "far"), ("connection", "line")):
            entity(cls, name)
        entity("reserve__upDown__group", "rs", "up", "g")
        value("reserve__upDown__group", ("rs", "up", "g"), "reserve_method", method)
        entity("reserve__upDown__group", "other", "up", "g")
        value("reserve__upDown__group", ("other", "up", "g"), "reserve_method", "timeseries_only")
        for name, (ratio, size, existing, by_alternative) in UNITS.items():
            entity("unit", name)
            link = (*LINKS.get(name, ("rs", "up")), name, "n")
            entity("reserve__upDown__unit__node", *link)
            value("reserve__upDown__unit__node", link, RATIO, ratio)
            value("unit", (name,), "existing", existing)
            if size is not None:
                value("unit", (name,), "virtual_unitsize", size)
            for alternative, parameters in by_alternative.items():
                for parameter, v in parameters.items():
                    value("unit", (name,), parameter, v, alternative)
        entity("reserve__upDown__connection__node", "rs", "up", "line", "n")
        value("reserve__upDown__connection__node", ("rs", "up", "line", "n"), RATIO, 1.0)
        value("connection", ("line",), "virtual_unitsize", 500.0)
        value("connection", ("line",), "existing", 2.0)
        for name, count, method_ in (("pair", 2.0, None), ("single", 1.0, None), ("bigger", 1.0, "invest_no_limit"), ("new", None, "invest_total")):
            entity("storage", name)
            entity("reserve__upDown__storage", "rs", "up", name)
            value("reserve__upDown__storage", ("rs", "up", name), RATIO, 1.0)
            if count is not None:
                value("storage", (name,), "number_of_existing_storages", count)
            if method_ is not None:
                value("storage", (name,), "invest_method", method_)
        db.commit_session("v90 test data")
    assert version_of(path) == 90
    return path


@pytest.mark.parametrize("method, named", [
    ("dynamic_and_large_failure", [
        "unit gas", "unit grows", "unit mixed", "unit nuclear", "connection line", "storage bigger", "storage new", "storage pair"]), ("dynamic_only", [])])
def test_the_upgrade_names_the_plants_with_a_smaller_requirement(tmp_path_factory, tmp_path, method, named) -> None:
    path = _database(tmp_path_factory, tmp_path / "db.sqlite", method)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        migrate_database(url_of(path), backup=False)
    lines = [line.strip() for line in out.getvalue().splitlines()]
    assert [line for line in lines if line.split(" ")[0] in ("unit", "connection", "storage")] == named
    assert ("A higher large_failure_ratio gives a margin" in out.getvalue()) == bool(named)
    with open_database_mapping(url_of(path)) as db:
        ratios = {pv["entity_byname"][2]: pv["parsed_value"] for pv in db.find_parameter_values(
            entity_class_name="reserve__upDown__unit__node", parameter_definition_name=RATIO)}
        text = db.get_item("parameter_definition", entity_class_name="reserve__upDown__unit__node", name=RATIO)["description"]
    assert ratios == {name: ratio for name, (ratio, *_rest) in UNITS.items()}
    assert "**one unit** of that size fails" in text
