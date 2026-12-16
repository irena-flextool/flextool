"""Description variants: a description that names items of extensions has one text per combination of them, and a
database gets the text of the extensions it has.

Design: ``specs/extensions/design.md`` §6 (base plus variants keyed by combinations of extensions; adding an
extension rewrites the affected descriptions; the guard over every combination) and §12 (``{"base": ..., "variants":
{"<ext>+<ext>": ...}}``, keys sorted and joined by ``+``).  Spec: ``specs/release_4.8.0/ext3/spec.md``.

The guard (:func:`test_no_description_names_an_absent_item`, :func:`test_variant_objects_are_complete`) runs over the
shipped registry: a later extension only adds its rules (``extensions.EXTENSIONS``, ``DESCRIPTION_VARIANTS``).
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import sqlite3
from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.update_flextool import extensions
from flextool.update_flextool.extensions import (
    DescriptionVariants,
    ExtensionTagError,
    add_extensions,
    attach_variants,
    import_sections,
    resolve_description,
    shipped_tags,
    variant_key,
)
from flextool.update_flextool.initialize_database import initialize_database

UC = "user_constraints"


def _schema() -> dict:
    return json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# The guard, over the shipped schema and every combination of its extensions
# ---------------------------------------------------------------------------


def _owners(schema: dict, tags) -> dict[str, set[str | None]]:
    """``{name: the tags of the items so named}`` over classes, definition names and value-list entries (``None``:
    core).  A name is absent from a database only when no item of that name is there."""
    owners: dict[str, set[str | None]] = {}
    for row in schema["entity_classes"]:
        owners.setdefault(row[0], set()).add(tags.classes.get(row[0]))
    for row in schema["parameter_definitions"]:
        owners.setdefault(row[1], set()).add(tags.definitions.get((row[0], row[1])))
    for name, value in schema["parameter_value_lists"]:
        owners.setdefault(str(value), set()).add(tags.value_list_entries.get((name, value)))
    return owners


def absent_names(text: str | None, installed: frozenset[str], owners: dict[str, set[str | None]]) -> set[str]:
    """The names in backticks of *text* (each identifier of a code span: ``model.start_year`` is two) that name an
    item of the schema none of which a database with core and *installed* has."""
    out: set[str] = set()
    for code in re.findall(r"`([^`]+)`", text or ""):
        for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code):
            tags = owners.get(name)
            if tags and not any(tag is None or tag in installed for tag in tags):
                out.add(name)
    return out


def _guard_failures(schema: dict, tags) -> list[str]:
    owners = _owners(schema, tags)
    names = sorted(tags.dependencies)
    failures = []
    for combination in extensions._combinations(names):
        installed = frozenset(combination)
        described = [(f"class {row[0]}", tags.classes.get(row[0]), row[2]) for row in schema["entity_classes"]]
        described += [(f"{row[0]}.{row[1]}", tags.definitions.get((row[0], row[1])), row[4])
                      for row in schema["parameter_definitions"]]
        for what, own_tag, description in described:
            if own_tag is not None and own_tag not in installed:
                continue  # the item itself is not in such a database
            absent = absent_names(resolve_description(description, installed), installed, owners)
            if absent:
                failures.append(f"{what} with {variant_key(installed) or 'core only'} names {sorted(absent)}")
    return failures


def test_no_description_names_an_absent_item() -> None:
    """For every combination of the shipped extensions, no description a database with core and that combination
    gets names a class, parameter or value-list entry the database lacks."""
    assert _guard_failures(_schema(), shipped_tags()) == []


def _object_failures(schema: dict, registry) -> list[str]:
    failures = []
    for section, column in (("entity_classes", 2), ("parameter_definitions", 4)):
        for row in schema[section]:
            description = row[column]
            if not isinstance(description, dict):
                continue
            what = "/".join(str(x) for x in row[:2 if section == "parameter_definitions" else 1])
            named = extensions._variant_extensions(description)
            wanted = {variant_key(c) for c in extensions._combinations(named)} - {""}
            if set(description) != {"base", "variants"} or not isinstance(description["base"], str):
                failures.append(f"{what}: not a base and variants object")
            elif set(description["variants"]) != wanted or not named <= set(registry):
                failures.append(f"{what}: variants {sorted(description['variants'])}, wanted {sorted(wanted)}")
            elif list(description["variants"]) != sorted(description["variants"]):
                failures.append(f"{what}: variant keys not sorted")
    return failures


def test_variant_objects_are_complete() -> None:
    """Each description with variants has one for every non-empty combination of the extensions it names (the
    base is the one for none), and names only extensions of the registry."""
    assert _object_failures(_schema(), shipped_tags().dependencies) == []


def test_the_guard_finds_a_base_naming_an_extension_item() -> None:
    """The guard itself: a core description that names ``constraint_flow_coeff`` fails for core only, and passes once
    its base no longer does; a variant object missing a combination fails the completeness check."""
    schema = _schema()
    row = next(r for r in schema["parameter_definitions"] if r[:2] == ["unit", "efficiency"])
    row[4] = "Weighted by `conversion_flow_coeff` and `constraint_flow_coeff`."
    assert _guard_failures(schema, shipped_tags()) == [
        f"unit.efficiency with {combination} names ['constraint_flow_coeff']"
        for combination in ("core only", "complex_investments", "reserves", "transfer_physics",
                            "complex_investments+reserves", "complex_investments+transfer_physics",
                            "reserves+transfer_physics", "complex_investments+reserves+transfer_physics")]
    row[4] = {"base": "Weighted by `conversion_flow_coeff`.",
              "variants": {UC: "Weighted by `conversion_flow_coeff` and `constraint_flow_coeff`."}}
    assert _guard_failures(schema, shipped_tags()) == []
    assert _object_failures(schema, shipped_tags().dependencies) == []
    two = copy.deepcopy(schema)
    two_row = next(r for r in two["parameter_definitions"] if r[:2] == ["unit", "efficiency"])
    two_row[4] = {"base": "b", "variants": {"other+" + UC: "x"}}
    assert _object_failures(two, {**shipped_tags().dependencies, "other": ()}) == [
        f"unit/efficiency: variants ['other+{UC}'], wanted ['other', 'other+{UC}', '{UC}']"]


# ---------------------------------------------------------------------------
# Resolution and the sync
# ---------------------------------------------------------------------------


VARIANT = {"base": "B", "variants": {UC: "U"}}


def test_resolution_follows_the_installed_extensions() -> None:
    assert variant_key(["b", "a", "a"]) == "a+b" and variant_key([]) == ""
    assert resolve_description(VARIANT, ()) == "B"
    assert resolve_description(VARIANT, [UC]) == "U"
    assert resolve_description(VARIANT) == "U"            # None: every extension
    assert resolve_description(VARIANT, ["other"]) == "B"  # an extension the description does not name
    assert resolve_description("plain", ()) == "plain" and resolve_description(None) is None
    two = {"base": "0", "variants": {"a": "A", "a+b": "AB", "b": "B"}}
    assert [resolve_description(two, s) for s in [(), ("a",), ("b",), ("b", "a"), None]] == ["0", "A", "B", "AB",
                                                                                              "AB"]
    template = {"extensions": {}, "entity_classes": [["c", [], VARIANT, None, True]],
                "parameter_definitions": [["c", "p", None, None, VARIANT, None], ["c", "q", None, None, "t", None]]}
    sections = import_sections(template, ())
    assert "extensions" not in sections
    assert sections["entity_classes"][0][2] == "B" and sections["parameter_definitions"][0][4] == "B"
    assert sections["parameter_definitions"][1][4] == "t"
    assert import_sections(template)["parameter_definitions"][0][4] == "U"
    assert template["parameter_definitions"][0][4] is VARIANT  # the template is not changed


def test_sync_attaches_the_variants_of_a_rule() -> None:
    """The migrated template has the text of every extension; the rule gives the others."""
    data = {"entity_classes": [["unit", [], "class text", None, True]],
            "parameter_definitions": [["unit", "efficiency", None, None, "full text", None]]}
    attach_variants(data, [DescriptionVariants("unit", "efficiency", (UC,), {"": "core text"}),
                           DescriptionVariants("unit", None, (UC,), {"": "core class"})])
    assert data["parameter_definitions"][0][4] == {"base": "core text", "variants": {UC: "full text"}}
    assert data["entity_classes"][0][2] == {"base": "core class", "variants": {UC: "class text"}}


@pytest.mark.parametrize("rule, match", [
    (DescriptionVariants("unit", "efficiency", (UC,), {}), "texts for"),
    (DescriptionVariants("unit", "efficiency", (UC,), {"": "b", UC: "u"}), "texts for"),
    (DescriptionVariants("unit", "efficiency", ("nope",), {"": "b"}), "unknown extensions"),
    (DescriptionVariants("unit", "no_such", (UC,), {"": "b"}), "no text description"),
])
def test_sync_refuses_a_wrong_rule(rule, match) -> None:
    data = {"entity_classes": [], "parameter_definitions": [["unit", "efficiency", None, None, "full", None]]}
    with pytest.raises(ExtensionTagError, match=match):
        attach_variants(data, [rule])


# ---------------------------------------------------------------------------
# A new database and adding an extension (a shipped schema with one variant)
# ---------------------------------------------------------------------------


@pytest.fixture
def variant_schema(tmp_path, monkeypatch) -> Path:
    """The shipped schema with ``unit.efficiency`` described "B" without user constraints, "U" with them."""
    schema = _schema()
    row = next(r for r in schema["parameter_definitions"] if r[:2] == ["unit", "efficiency"])
    row[4] = copy.deepcopy(VARIANT)
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    monkeypatch.setattr(extensions, "_shipped", lambda: schema)
    return path


def _efficiency_text(path: Path) -> str:
    con = sqlite3.connect(path)
    try:
        (text,) = con.execute("SELECT d.description FROM parameter_definition d JOIN entity_class c "
                              "ON c.id = d.entity_class_id WHERE c.name = 'unit' AND d.name = 'efficiency'"
                              ).fetchone()
    finally:
        con.close()
    return text


def test_a_new_database_gets_the_variant_of_its_extensions(variant_schema, tmp_path) -> None:
    _quiet(initialize_database, str(variant_schema), str(tmp_path / "core.sqlite"), extensions=())
    _quiet(initialize_database, str(variant_schema), str(tmp_path / "full.sqlite"))
    assert _efficiency_text(tmp_path / "core.sqlite") == "B"
    assert _efficiency_text(tmp_path / "full.sqlite") == "U"


def test_adding_an_extension_rewrites_the_description(variant_schema, tmp_path) -> None:
    path = tmp_path / "core.sqlite"
    _quiet(initialize_database, str(variant_schema), str(path), extensions=())
    assert _quiet(add_extensions, str(path), [UC]) == {UC}
    assert _efficiency_text(path) == "U"


def test_adding_an_extension_keeps_an_edited_description(variant_schema, tmp_path) -> None:
    path = tmp_path / "core.sqlite"
    _quiet(initialize_database, str(variant_schema), str(path), extensions=())
    con = sqlite3.connect(path)
    try:
        con.execute("UPDATE parameter_definition SET description = 'mine' WHERE name = 'efficiency' AND "
                    "entity_class_id = (SELECT id FROM entity_class WHERE name = 'unit')")
        con.commit()
    finally:
        con.close()
    _quiet(add_extensions, str(path), [UC])
    assert _efficiency_text(path) == "mine"


def test_items_by_extension_names_classes_parameters_and_choices() -> None:
    """The items an input holds, by extension: the ``constraint`` class, ``unit.constraint_capacity_coeff`` and the
    ``senses`` entry *less_than* of ``constraint.sense`` are user constraints; ``unit.existing`` and the
    ``invest_methods`` entry *invest_total* of ``unit.invest_method`` are core."""
    from flextool.update_flextool.extensions import items_by_extension

    assert items_by_extension(
        ["constraint", "unit"], [("unit", "constraint_capacity_coeff"), ("unit", "existing")],
        [("constraint", "sense", "less_than"), ("unit", "invest_method", "invest_total")]) == {
        UC: ["constraint", "constraint.sense = less_than", "unit.constraint_capacity_coeff"]}
