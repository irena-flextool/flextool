"""A database whose own list of allowed values is not FlexTool's: ``storage_methods`` holds *node_is_the_storage*,
*round_trip* and *separate*, and the default of ``storage.storage_method`` is *round_trip*.  Built from the shipped schema's
JSON; the storage ``battery`` has no method of its own.  Also what is said about it, by hand."""
from __future__ import annotations

import json
from pathlib import Path

from spinedb_api import import_data

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

LIST, OWN = "storage_methods", ("node_is_the_storage", "round_trip", "separate")

NOT_FLEXTOOLS = (
    "This database's own list of allowed values is not FlexTool's: the list storage_methods, of storage.storage_method, does "
    "not have round_trip_combined_limit.\n")
#: What to do; {url} is the database as an URL.
WHAT_WORKS = (
    "flextool-reset-defaults cannot put this right, and neither can upgrading this file again. What you can do:\n"
    "- If you have an older copy of the database, upgrade that one with this FlexTool and run it. If its list is not "
    "FlexTool's either, this message comes again.\n"
    "- Or move the data to a new database through an Excel file:\n"
    "    flextool-export-to-tabular {url} MODEL.xlsx\n"
    "    flextool-read-tabular-input sqlite:///NEW.sqlite --tabular-file-path MODEL.xlsx\n"
    "  If the second command names something that a FlexTool database does not take, correct it in the Excel file and run "
    "the command again.\n"
    "The new database has FlexTool's defaults: give the entities that should have another value a value of their own.")


def foreign_list_db(path: Path, method: str | None = None) -> str:
    """The database at *path*; *method*: the storage's own ``storage_method``.  Returns the URL."""
    schema = json.loads(package_data_path("schemas/spinedb_schema.json").read_text(encoding="utf-8"))
    schema["parameter_value_lists"] = [
        *(row for row in schema["parameter_value_lists"] if row[0] != LIST), *([LIST, member] for member in OWN)]
    for row in schema["parameter_definitions"]:
        if row[:2] == ["storage", "storage_method"]:
            row[2] = "round_trip"
    template = path.with_suffix(".json")
    template.write_text(json.dumps(schema), encoding="utf-8")
    initialize_database(str(template), str(path), verbose=False)
    template.unlink()
    url = f"sqlite:///{path.resolve().as_posix()}"
    values = [("storage", "battery", "unit_size_energy", 5.0, "base")]
    if method is not None:
        values.append(("storage", "battery", "storage_method", method, "base"))
    with open_database_mapping(url) as db:
        _count, errors = import_data(db, scenarios=["S"], scenario_alternatives=[("S", "base")],
                                     entities=[("storage", "battery")], parameter_values=values)
        assert not errors, errors
        db.commit_session("a storage")
    return url
